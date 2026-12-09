"""Resumable, checkpointed multi-model runner for SpectroBench (Reading, Text-Only Controls, Drawing).

Saves one JSONL per model in --out-dir/<model_tag>.jsonl.
Every record logs:
  model_tag, model_version, id, task, subtask, eval_mode (read/text_only/draw), split,
  ground_truth, final_answer, valid_format, ok, elapsed_s, attempts,
  thinking_tokens, output_tokens, cost_usd, text (full raw response), error
Never skips gateway failures: on resume, any item missing or ok==False is automatically retried!
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from api import MODEL_CONFIGS, call_model

WRITE_LOCKS = {}
LOCK_GUARD = threading.Lock()


def get_lock(path):
    with LOCK_GUARD:
        if path not in WRITE_LOCKS:
            WRITE_LOCKS[path] = threading.Lock()
        return WRITE_LOCKS[path]


def load_done_keys(jsonl_path):
    done = set()
    if not os.path.exists(jsonl_path):
        return done
    with open(jsonl_path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if r.get("ok"):
                done.add((r["id"], r["eval_mode"]))
    return done


def build_jobs(manifest_items, modes, task_filter=None):
    jobs = []
    for it in manifest_items:
        t = it["task"]
        if task_filter and t not in task_filter:
            continue
        if t in ("R1", "R2", "R3", "R4"):
            if "read" in modes:
                if t == "R1":
                    # R1 asked TWICE: open-ended first, then 10-way MC
                    jobs.append({
                        "id": f"{it['id']}_open",
                        "base_id": it["id"],
                        "task": "R1_open",
                        "subtask": it.get("subtask", ""),
                        "split": it.get("split", "all"),
                        "eval_mode": "read",
                        "task_type": "open_word",
                        "png": it["png"],
                        "prompt": it["prompt_open"],
                        "ground_truth": it["ground_truth_word"],
                    })
                    jobs.append({
                        "id": f"{it['id']}_mc10",
                        "base_id": it["id"],
                        "task": "R1_mc10",
                        "subtask": it.get("subtask", ""),
                        "split": it.get("split", "all"),
                        "eval_mode": "read",
                        "task_type": "mc10",
                        "png": it["png"],
                        "prompt": it["prompt_mc10"],
                        "ground_truth": it["ground_truth_mc10"],
                    })
                else:
                    jobs.append({
                        "id": it["id"],
                        "base_id": it["id"],
                        "task": t,
                        "subtask": it.get("subtask", ""),
                        "split": it.get("split", "all"),
                        "eval_mode": "read",
                        "task_type": it["task_type"],
                        "png": it["png"],
                        "prompt": it["prompt"],
                        "ground_truth": it["ground_truth"],
                    })
            if "text_only" in modes:
                if t == "R1":
                    jobs.append({
                        "id": f"{it['id']}_mc10",
                        "base_id": it["id"],
                        "task": "R1_mc10",
                        "subtask": it.get("subtask", ""),
                        "split": it.get("split", "all"),
                        "eval_mode": "text_only",
                        "task_type": "mc10",
                        "png": None,
                        "prompt": it["prompt_mc10_text_only"],
                        "ground_truth": it["ground_truth_mc10"],
                    })
                elif t == "R2" or (t == "R4" and it.get("subtask") == "chord_mc4"):
                    jobs.append({
                        "id": it["id"],
                        "base_id": it["id"],
                        "task": t,
                        "subtask": it.get("subtask", ""),
                        "split": it.get("split", "all"),
                        "eval_mode": "text_only",
                        "task_type": it["task_type"],
                        "png": None,
                        "prompt": it["prompt_text_only"],
                        "ground_truth": it["ground_truth"],
                    })
        elif t in ("D1", "D2", "D3"):
            if "draw" in modes:
                jobs.append({
                    "id": it["id"],
                    "base_id": it["id"],
                    "task": t,
                    "subtask": it.get("subtask", ""),
                    "split": it.get("split", "all"),
                    "eval_mode": "draw",
                    "task_type": "draw_code",
                    "png": None,
                    "prompt": it["prompt"],
                    "ground_truth": it["ground_truth"],
                })
    return jobs


def run_one_model(model_tag, jobs, out_dir, workers_override=None):
    os.makedirs(out_dir, exist_ok=True)
    out_p = os.path.join(out_dir, f"{model_tag}.jsonl")
    done = load_done_keys(out_p)
    todo = [j for j in jobs if (j["id"], j["eval_mode"]) not in done]
    print(f"=== [{model_tag}] {len(todo)}/{len(jobs)} remaining (cached {len(done)}) ===", flush=True)
    if not todo:
        return

    cfg = MODEL_CONFIGS[model_tag]
    max_w = workers_override or cfg.get("max_workers", 4)
    lock = get_lock(out_p)
    completed = 0
    ok_cnt = 0
    t_start = time.time()

    def _exec(job):
        res = call_model(
            model_tag,
            job["prompt"],
            png_path=job["png"],
            task_type=job["task_type"],
            is_draw=(job["eval_mode"] == "draw"),
        )
        rec = {
            "model_tag": model_tag,
            "id": job["id"],
            "base_id": job["base_id"],
            "task": job["task"],
            "subtask": job["subtask"],
            "split": job["split"],
            "eval_mode": job["eval_mode"],
            "task_type": job["task_type"],
            "ground_truth": job["ground_truth"],
            "timestamp": round(time.time(), 1),
            **res,
        }
        with lock:
            with open(out_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    with ThreadPoolExecutor(max_workers=max_w) as ex:
        fmap = {ex.submit(_exec, j): j for j in todo}
        for fut in as_completed(fmap):
            rec = fut.result()
            completed += 1
            if rec.get("ok"):
                ok_cnt += 1
            if completed <= 5 or completed % 10 == 0 or completed == len(todo) or not rec.get("ok"):
                ans_disp = str(rec.get("final_answer", ""))[:28].replace("\n", " ")
                gt_disp = str(rec.get("ground_truth", ""))[:24]
                tt = rec.get("thinking_tokens", 0)
                print(
                    f"  [{model_tag:18s} {completed:3d}/{len(todo):3d}] {rec['eval_mode']:9s} {rec['id']:13s} "
                    f"ok={rec.get('ok')} val={rec.get('valid_format')} ({rec.get('elapsed_s',0):5.1f}s tt={tt:5d}) "
                    f"GT='{gt_disp}' | ANS='{ans_disp}'",
                    flush=True,
                )
    print(f"=== [{model_tag}] FINISHED {ok_cnt}/{len(todo)} ok in {time.time() - t_start:.1f}s ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", required=True, help="Comma-separated model tags")
    ap.add_argument("--modes", default="read,text_only,draw", help="Comma-separated: read,text_only,draw")
    ap.add_argument("--tasks", default="", help="Optional comma-separated tasks e.g. R1,R2,D1")
    ap.add_argument("--workers", type=int, default=0, help="Override per-model concurrency")
    ap.add_argument("--parallel-models", action="store_true", help="Run all listed models concurrently")
    args = ap.parse_args()

    items = json.load(open(args.manifest, encoding="utf-8"))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    task_filter = {t.strip() for t in args.tasks.split(",") if t.strip()} if args.tasks else None
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    jobs = build_jobs(items, modes, task_filter=task_filter)
    print(f"Built {len(jobs)} jobs per model across modes={modes} tasks={task_filter or 'ALL'}", flush=True)

    if args.parallel_models and len(models) > 1:
        with ThreadPoolExecutor(max_workers=len(models)) as ex:
            futs = [ex.submit(run_one_model, m, jobs, args.out_dir, args.workers or None) for m in models]
            for f in futs:
                f.result()
    else:
        for m in models:
            run_one_model(m, jobs, args.out_dir, args.workers or None)


if __name__ == "__main__":
    main()
