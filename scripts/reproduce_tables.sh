#!/usr/bin/env bash
# Recompute every reading and drawing score in the paper from the released model outputs.
# Needs no API key and no GPU, and finishes in a few seconds.
set -euo pipefail
cd "$(dirname "$0")/.."
MODELS=gemini-4-neon,gpt-6.2-astra,gemini-4-carbon,claude-opus-5-5,minimax-m3,deepseek-v4-vision
python spectrobench/score_all.py \
  --manifest data/manifests/spectrobench_500.json \
  --res-dir results/model_outputs \
  --models "$MODELS" \
  --draw-scores results/draw_scores.json \
  --out outputs/summary.json
