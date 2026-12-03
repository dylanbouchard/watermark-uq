#!/usr/bin/env bash
# Every pass for every model of the study on one GPU, one model after another.
#
#   bash scripts/run_all.sh results
#
# Per model, up to three stages, each skipped when its outputs already exist (so the script can be
# restarted, and a later run adds only what is missing):
#   1. answers    scripts/run_vllm.py: each dataset under five conditions (no watermark, KGW,
#                 DiPmark, Gumbel, SynthID); per question and condition the original response +
#                 5 under one key, 5 under fresh keys, 5 with echoed salts (16 answers).
#                 -> <out>/<dataset>/<model>.jsonl.gz
#   2. tf         scripts/run_teacher_forced.py: full-vocabulary statistics and unconditional
#                 log-probabilities of the original answers. -> <out>/<dataset>/<model>.tf.jsonl.gz
#   (reflexive)   scripts/run_reflexive.py, only with STAGES including "reflexive": the model
#                 judges its own original answers. -> <out>/<dataset>/<model>.reflexive.jsonl.gz
# Logs: <out>/<model>.<stage>.log.
#
# Environment: MODELS, DATASETS ("name:max_new_tokens ..."; prompts are data/<name>_1000.jsonl, or
# data/<name>.jsonl if that does not exist),
# SCHEMES (default "none KGW DiPmark Gumbel SynthID"; e.g. SCHEMES=GumbelSoft for one more scheme into
# a separate output directory), STAGES (default "answers reflexive"; add "tf" for the teacher-forced pass), DELETE_MODELS=1 (default: delete each model's download
# after its stages, for a small disk), HF_HOME (model cache). Run with the vLLM environment's
# python first on PATH.
set -euo pipefail

OUT=${1:?output directory}
DELETE_MODELS=${DELETE_MODELS:-1}
MODELS=${MODELS:-"microsoft/phi-4 google/gemma-4-12B-it Qwen/Qwen3-8B meta-llama/Llama-3.1-8B-Instruct nvidia/NVIDIA-Nemotron-Nano-9B-v2"}
DATASETS=${DATASETS:-"nq_open:64 popqa:64 gsm_plus:32"}
STAGES=${STAGES:-"answers reflexive"}
SCHEMES=${SCHEMES:-"none KGW DiPmark Gumbel SynthID"}
LAST_SCHEME=${SCHEMES##* }  # run_vllm.py writes the schemes in order; the last one marks a finished job

cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p "$OUT"

stage() { [[ " $STAGES " == *" $1 "* ]]; }
# Prompts for dataset NAME: data/NAME_1000.jsonl if present, else data/NAME.jsonl.
prompts() { if [[ -f "data/$1_1000.jsonl" ]]; then echo "data/$1_1000.jsonl"; else echo "data/$1.jsonl"; fi; }

for MODEL in $MODELS; do
  NAME=${MODEL//\//__}
  echo "== $MODEL  ($(date))"

  if stage answers; then
    JOBS=()
    for D in $DATASETS; do
      DS=${D%%:*}; TOK=${D##*:}
      mkdir -p "$OUT/$DS"
      [[ -s "$OUT/$DS/$NAME.jsonl.gz" ]] || JOBS+=(--job "$(prompts "$DS")" "$OUT/$DS/$NAME.jsonl.gz.part" "$TOK")
    done
    if (( ${#JOBS[@]} )); then
      python scripts/run_vllm.py --model "$MODEL" --check --schemes $SCHEMES "${JOBS[@]}" 2>&1 | tee "$OUT/$NAME.answers.log" \
        | grep -E --line-buffered "z right key|answers written|Error" || true
      for D in $DATASETS; do
        DS=${D%%:*}; STEM=$(basename "$(prompts "$DS")" .jsonl)  # run_vllm.py logs the prompt file's name
        if grep -q "^${STEM} ${LAST_SCHEME}: .* answers written" "$OUT/$NAME.answers.log" 2>/dev/null; then
          mv "$OUT/$DS/$NAME.jsonl.gz.part" "$OUT/$DS/$NAME.jsonl.gz"
        elif [[ ! -s "$OUT/$DS/$NAME.jsonl.gz" ]]; then
          echo "!! $MODEL: answers for $DS did not finish; see $OUT/$NAME.answers.log"
        fi
      done
    fi
  fi

  for D in $DATASETS; do
    DS=${D%%:*}
    ANSWERS="$OUT/$DS/$NAME.jsonl.gz"
    [[ -s "$ANSWERS" ]] || continue
    if stage reflexive && [[ ! -s "$OUT/$DS/$NAME.reflexive.jsonl.gz" ]]; then
      if python scripts/run_reflexive.py --model "$MODEL" --prompts "$(prompts "$DS")" --answers "$ANSWERS" \
          --out "$OUT/$DS/$NAME.reflexive.jsonl.gz.part" > "$OUT/$NAME.$DS.reflexive.log" 2>&1; then
        mv "$OUT/$DS/$NAME.reflexive.jsonl.gz.part" "$OUT/$DS/$NAME.reflexive.jsonl.gz"
        grep "calls written" "$OUT/$NAME.$DS.reflexive.log" || true
      else
        echo "!! $MODEL: reflexive pass for $DS failed; see $OUT/$NAME.$DS.reflexive.log"
      fi
    fi
    if stage tf && [[ ! -s "$OUT/$DS/$NAME.tf.jsonl.gz" ]]; then
      if PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
          python scripts/run_teacher_forced.py --model "$MODEL" --answers "$ANSWERS" --out "$OUT/$DS/$NAME.tf" \
          > "$OUT/$NAME.$DS.tf.log" 2>&1; then
        tail -n 1 "$OUT/$NAME.$DS.tf.log"
      else
        echo "!! $MODEL: teacher-forced pass for $DS failed; see $OUT/$NAME.$DS.tf.log"
      fi
    fi
  done

  if [[ "$DELETE_MODELS" == 1 ]]; then  # the whole download cache: recent huggingface_hub keeps shared blobs
    rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub" "${HF_HOME:-$HOME/.cache/huggingface}/xet"
  fi
done
echo "== done ($(date))"
