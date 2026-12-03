#!/bin/bash
# Regenerate the token-overlap, event-E and salt statistics behind Tables overlap_excess,
# overlap_position and event_e of the appendix, and the noncompliance checks.
# Usage: analysis/overlap/regenerate_all.sh [RESULTS_DIR]
# Needs the raw generation files (results/<dataset>/<model>.jsonl.gz) and results/<dataset>/table/scores.parquet.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
RES=${1:-results}
cd "$ROOT"
"$HERE/run_pass.sh" "$RES" --force                    # per-question counts from the raw generations
python "$HERE/analyze.py" "$RES"                      # tables/t1..t6
python "$HERE/a23_noncompliance.py" "$HERE" "$RES"    # a23_rates.csv, a23_auroc.csv
python "$HERE/a23_recovery.py" "$HERE" "$RES"         # a23_recovery.csv
python "$HERE/template_suffix.py" "$RES" > "$HERE/tables/template_suffix.txt"
echo REGENERATED
