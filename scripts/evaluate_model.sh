#!/usr/bin/env bash
# Evaluate one model end to end: query the model, run its drawings, transcribe them, and score.
# Usage: bash scripts/evaluate_model.sh <model_tag>   (the tag must exist in spectrobench/api.py MODEL_CONFIGS)
set -euo pipefail
cd "$(dirname "$0")/.."
M="$1"
MAN=data/manifests/spectrobench_500.json
OUT=outputs/$M
mkdir -p "$OUT"

# 1. Query the model. 825 calls: 600 Read prompts, 225 Read prompts without the picture, 100 Draw prompts.
python spectrobench/run_eval.py --manifest $MAN --out-dir "$OUT/model_outputs" --models "$M"

# 2. Check and run each drawing, convert it to audio with Griffin-Lim, and build the shuffled control.
python spectrobench/score_drawing.py --action synth --manifest $MAN --res-dir "$OUT/model_outputs" --models "$M" \
  --wav-root "$OUT/painted_wavs" --exec-json "$OUT/draw_exec.json" --asr-manifest "$OUT/draw_asr_manifest.json" --asr-tar ""

# 3. Transcribe the drawn speech with Whisper-large-v3 and wav2vec 2.0.
python spectrobench/asr.py --manifest "$OUT/draw_asr_manifest.json" --wav-root "$OUT/painted_wavs" --out "$OUT/draw_asr_results.json"

# 4. Aggregate drawing scores, then reading and drawing together.
python spectrobench/score_drawing.py --action aggregate --manifest $MAN --exec-json "$OUT/draw_exec.json" \
  --asr-json "$OUT/draw_asr_results.json" --ceiling-asr-json results/ceiling_gl_asr_results.json --out-json "$OUT/draw_scores.json"
python spectrobench/score_all.py --manifest $MAN --res-dir "$OUT/model_outputs" --models "$M" \
  --draw-scores "$OUT/draw_scores.json" --out "$OUT/summary.json"
