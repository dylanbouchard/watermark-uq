#!/usr/bin/env bash
# Per-sentence echoed salts on FActScore (100 words) for the five study models, one after another.
#
#   HF_TOKEN=... bash scripts/run_persent.sh results_persent
#
# Per model: scripts/run_vllm.py --variants persent under every scheme (no watermark, KGW, DiPmark,
# Gumbel, SynthID, GumbelSoft), key 42 like the existing runs, so the originals (fixed sample 0)
# in results/factscore_100w and results/gumbelsoft/factscore_100w pair with these samples.
# -> <out>/factscore_100w/<model>.jsonl.gz (".part" until the last scheme is written).
# Logs: <out>/<model>.persent.log. A finished model is skipped on restart.
# Environment: MODELS, SCHEMES, DELETE_MODELS=1 (delete each model download afterwards), HF_HOME.
set -euo pipefail

OUT=${1:?output directory}
DELETE_MODELS=${DELETE_MODELS:-1}
MODELS=${MODELS:-"Qwen/Qwen3-8B microsoft/phi-4 nvidia/NVIDIA-Nemotron-Nano-9B-v2 google/gemma-4-12B-it meta-llama/Llama-3.1-8B-Instruct"}  # ungated first
SCHEMES=${SCHEMES:-"none KGW DiPmark Gumbel SynthID GumbelSoft"}
LAST_SCHEME=${SCHEMES##* }

cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p "$OUT/factscore_100w"

for MODEL in $MODELS; do
  NAME=${MODEL//\//__}
  FINAL="$OUT/factscore_100w/$NAME.jsonl.gz"
  [[ -s "$FINAL" ]] && { echo "== $MODEL: done already"; continue; }
  echo "== $MODEL  ($(date))"
  python scripts/run_vllm.py --model "$MODEL" --variants persent --schemes $SCHEMES \
      --job data/factscore_100w.jsonl "$FINAL.part" 256 > "$OUT/$NAME.persent.log" 2>&1 || true
  if grep -q "^factscore_100w ${LAST_SCHEME}: .* answers written" "$OUT/$NAME.persent.log"; then
    mv "$FINAL.part" "$FINAL"
    (cd "$OUT/factscore_100w" && sha256sum "$NAME.jsonl.gz" > "$NAME.jsonl.gz.sha256")
    echo "   finished: $FINAL"
  else
    echo "!! $MODEL did not finish; see $OUT/$NAME.persent.log"
  fi
  if [[ "$DELETE_MODELS" == 1 ]]; then
    rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub" "${HF_HOME:-$HOME/.cache/huggingface}/xet"
  fi
done
echo "== done ($(date))"
