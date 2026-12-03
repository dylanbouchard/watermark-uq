"""AUROC of every confidence score in results/<dataset>/table/scores.parquet, with the labels of one judge.

    PYTHONPATH=src python scripts/auroc_tables.py --dataset triviaqa --judge gemini-3.5-flash-lite

Scores: table/scores.parquet (written by export_results.py). Labels: table/grades.<judge>.jsonl.gz
(written by grade_tables.py). The two are joined on model, scheme, id, dup, and the `correct`
column of scores.parquet is replaced by the judge's label. The table is then made by
score_uq.auroc_table, unchanged, so the numbers are the ones score_uq.py would write to auroc.csv
with these labels.

Writes results/<dataset>/table/auroc.<judge>.parquet (a rerun takes a few minutes): one row per
model, scheme and scorer, with the columns of score_uq.py's auroc.csv. Parquet, because .gitignore
lets only .parquet and .jsonl.gz files of the table folder into git.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from score_uq import auroc_table  # noqa: E402

KEY = ["model", "scheme", "id", "dup"]


def labelled_scores(dataset, judge):
    """scores.parquet with `correct` replaced by the label of `judge` (empty where it has none)."""
    table = ROOT / "results" / dataset / "table"
    scores = pd.read_parquet(table / "scores.parquet").drop(columns="correct")
    with gzip.open(table / f"grades.{judge}.jsonl.gz", "rt", encoding="utf-8") as f:
        grades = pd.DataFrame([json.loads(line) for line in f])
    return scores.merge(grades[KEY + ["correct"]], on=KEY, how="left", validate="one_to_one")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--judge", required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args(argv)

    df = labelled_scores(args.dataset, args.judge)
    print(f"{args.dataset}, {args.judge}: {len(df)} rows with scores, "
          f"{int(df.correct.isna().sum())} of them without a label", flush=True)
    tab = auroc_table(df, args.n_boot)
    out = ROOT / "results" / args.dataset / "table" / f"auroc.{args.judge}.parquet"
    tab.to_parquet(out, index=False)
    print(f"wrote {out} ({len(tab)} rows)")


if __name__ == "__main__":
    main()
