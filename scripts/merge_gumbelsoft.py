"""Merge the separately run GumbelSoft condition into the short-form result files.

    PYTHONPATH=src python scripts/merge_gumbelsoft.py            # all four short-form datasets

GumbelSoft was generated and scored after the other schemes (results/gumbelsoft/<dataset>/: answer and
reflexive files, uq_<model>/<model>.scores.csv.gz from score_uq.py, table/grades.<judge>.jsonl.gz from
grade_tables.py). Per dataset this script
  * replaces the GumbelSoft rows of results/<dataset>/uq/<model>.scores.csv.gz with those scores, adding
    verbalized confidence (verb_2s, verb_2s_strict) parsed from the GumbelSoft reflexive file and, when
    results/gumbelsoft/<dataset>/<model>.ptrue_uqlm.jsonl.gz exists, the P(True) scores of score_reflexive.py;
  * replaces the GumbelSoft rows of results/<dataset>/table/grades.<judge>.jsonl.gz with its grades.
Rerun after new GumbelSoft inputs arrive; then run export_results.py, auroc_tables.py and the table scripts.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_reflexive import ptrue_scores, verb_lenient, verb_strict, verdict_ids  # noqa: E402

DATASETS = ["triviaqa", "nq_open", "popqa", "gsm_plus"]
JUDGE = "gemini-3.5-flash-lite"
SCHEME = "GumbelSoft"


def rows(path):
    return [json.loads(l) for l in gzip.open(path, "rt")] if path.exists() else []


def merge_scores(ds, stem):
    src = ROOT / "results" / "gumbelsoft" / ds / f"uq_{stem}" / f"{stem}.scores.csv.gz"
    dst = ROOT / "results" / ds / "uq" / f"{stem}.scores.csv.gz"
    new = pd.read_csv(src, dtype={"id": str})
    new = new[new.scheme == SCHEME].copy()
    last = new.groupby("id").dup.transform("max") == new.dup  # reflexive calls judged the last occurrence
    refl = {}
    for r in rows(ROOT / "results" / "gumbelsoft" / ds / f"{stem}.reflexive.jsonl.gz"):
        if r["task"] == "verb_2s" and r["variant"] == "fixed" and r["scheme"] == r["answer_scheme"] == SCHEME:
            refl[r["id"]] = {"verb_2s": verb_lenient(r["text"]), "verb_2s_strict": verb_strict(r["text"])}
    prow = rows(ROOT / "results" / "gumbelsoft" / ds / f"{stem}.ptrue_uqlm.jsonl.gz")
    if prow:  # verdict token ids from this model's existing P(True) calls plus the GumbelSoft ones
        t0, f0 = verdict_ids(rows(ROOT / "results" / ds / f"{stem}.ptrue_uqlm.jsonl.gz") + prow)
        for r in prow:
            refl.setdefault(r["id"], {}).update(ptrue_scores(r, t0, f0))
    cols = sorted({k for v in refl.values() for k in v})
    for c in cols:
        new[c] = [refl.get(i, {}).get(c, np.nan) if l else np.nan for i, l in zip(new.id, last)]
    old = pd.read_csv(dst, dtype={"id": str})
    out = pd.concat([old[old.scheme != SCHEME], new], ignore_index=True)[list(dict.fromkeys(list(old.columns) + list(new.columns)))]
    out.to_csv(dst, index=False)
    return len(new), cols


def merge_grades(ds):
    src = ROOT / "results" / "gumbelsoft" / ds / "table" / f"grades.{JUDGE}.jsonl.gz"
    dst = ROOT / "results" / ds / "table" / f"grades.{JUDGE}.jsonl.gz"
    new = [r for r in rows(src) if r["scheme"] == SCHEME]
    old = [r for r in rows(dst) if r["scheme"] != SCHEME]
    with gzip.open(dst, "wt", encoding="utf-8") as f:
        for r in old + new:
            f.write(json.dumps(r) + "\n")
    return len(new)


def main():
    for ds in DATASETS:
        for stem in sorted(p.name.removeprefix("uq_") for p in (ROOT / "results" / "gumbelsoft" / ds).glob("uq_*")):
            n, cols = merge_scores(ds, stem)
            print(f"{ds} {stem}: {n} GumbelSoft score rows (+ {', '.join(cols) or 'no reflexive columns'})")
        print(f"{ds}: {merge_grades(ds)} GumbelSoft grades")


if __name__ == "__main__":
    main()
