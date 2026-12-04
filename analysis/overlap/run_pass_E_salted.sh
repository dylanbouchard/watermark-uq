#!/bin/bash
# Event E recount over all salted positions (pass_E_salted.py), same files as run_pass.sh.
# Usage: analysis/overlap/run_pass_E_salted.sh RESULTS_DIR PER_FILE_DIR [CHECK_DIR]
# Writes PER_FILE_DIR/<dataset>__<model>.Esalted.csv.gz next to pass_v2.py's .E.csv.gz (never overwritten),
# and, with CHECK_DIR, the old count from the same pass as CHECK_DIR/<dataset>__<model>.E.csv.gz.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
RES=$1; OUT=$2; CHK=$3
PY=${PYTHON:-python}
jobs_list=()
for d in triviaqa nq_open popqa gsm_plus factscore_100w gumbelsoft/triviaqa gumbelsoft/nq_open gumbelsoft/popqa gumbelsoft/gsm_plus gumbelsoft/factscore_100w; do
  for pair in "Qwen__Qwen3-8B Qwen/Qwen3-8B" "meta-llama__Llama-3.1-8B-Instruct unsloth/Llama-3.1-8B-Instruct" "google__gemma-4-12B-it google/gemma-4-12B-it" "microsoft__phi-4 microsoft/phi-4" "nvidia__NVIDIA-Nemotron-Nano-9B-v2 nvidia/NVIDIA-Nemotron-Nano-9B-v2"; do
    set -- $pair
    f=$RES/$d/$1.jsonl.gz; name=${d//\//_}__$1
    if [ -f "$f" ]; then jobs_list+=("$f $2 $OUT/$name.Esalted.csv.gz ${CHK:+$CHK/$name.E.csv.gz}"); fi
  done
done
printf '%s\n' "${jobs_list[@]}" | xargs -P 5 -L 1 bash -c \
  'if [ -n "$3" ]; then '"$PY"' '"$HERE"'/pass_E_salted.py "$0" "$1" "$2" --check "$3"; else '"$PY"' '"$HERE"'/pass_E_salted.py "$0" "$1" "$2"; fi || echo "FAILED $0"'
echo PASS_E_SALTED_DONE
