#!/bin/bash
# Run pass_v2.py over every raw generation file. Usage: analysis/overlap/run_pass.sh [RESULTS_DIR] [--force]
# Outputs go to analysis/overlap/per_file/. Needs the raw generation files (results/<dataset>/<model>.jsonl.gz).
set -e
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
RES=${1:-results}; FORCE=$2
OUT=$HERE/per_file
cd "$ROOT"; mkdir -p "$OUT"
jobs_list=()
for d in triviaqa nq_open popqa gsm_plus factscore_100w gumbelsoft/triviaqa gumbelsoft/nq_open gumbelsoft/popqa gumbelsoft/gsm_plus gumbelsoft/factscore_100w; do
  for pair in "Qwen__Qwen3-8B Qwen/Qwen3-8B" "meta-llama__Llama-3.1-8B-Instruct unsloth/Llama-3.1-8B-Instruct" "google__gemma-4-12B-it google/gemma-4-12B-it" "microsoft__phi-4 microsoft/phi-4" "nvidia__NVIDIA-Nemotron-Nano-9B-v2 nvidia/NVIDIA-Nemotron-Nano-9B-v2"; do
    set -- $pair
    f=$RES/$d/$1.jsonl.gz; o=$OUT/${d//\//_}__$1
    if [ -f "$f" ] && { [ "$FORCE" = "--force" ] || [ ! -f "$o.O.csv.gz" ]; }; then jobs_list+=("$f $2 $o"); fi
  done
done
printf '%s\n' "${jobs_list[@]}" | xargs -P 5 -L 1 bash -c 'python '"$HERE"'/pass_v2.py "$0" "$1" "$2" 2>/dev/null || echo "FAILED $0"'
echo PASS_DONE
