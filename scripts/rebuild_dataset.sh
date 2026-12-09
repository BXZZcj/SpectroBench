#!/usr/bin/env bash
# Rebuild SpectroBench from its sources. To only recreate the items that are not shipped, use dataset/synthesize_local.py. The released data/ folder already contains the result,
# so this is only needed to audit or modify the construction.
# Requires macOS (the `say` and `afconvert` tools, and /usr/share/dict/words) and a local copy of Common Voice 17.0.
set -euo pipefail
cd "$(dirname "$0")/.."
CV17_ROOT="$1"   # root of Common Voice 17.0, with en/validated.tsv and the clips or tar shards

python dataset/extract_r1_commonvoice.py --cv17-root "$CV17_ROOT"  # R1 candidates, checked against the release
python dataset/build_synthetic.py                                 # R2, R3 candidates, R4, D1 to D3 (macOS voices)
# Optional: recompute the recognizer filter. The released results are in data/sources/.
#   python spectrobench/asr.py --manifest <candidate manifest> --wav-root data --out data/sources/asr_filter_results.json
python dataset/finalize.py                                        # keep recordings both recognizers transcribe correctly
python dataset/verify.py                                          # counts, balance, overlap and SHA-256
