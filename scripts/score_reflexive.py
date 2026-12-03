"""Reflexive scores of every original short-form answer, and their AUROC per watermark scheme.

    PYTHONPATH=src python scripts/score_reflexive.py --dataset nq_open     # every model in results/nq_open

Inputs per model, in results/<dataset>/:
  <model>.reflexive.jsonl.gz    scripts/run_reflexive.py default tasks; here only verb_2s is used
                                (its LM-Polygraph P(True) replies rarely put the verdict first)
  <model>.ptrue_uqlm.jsonl.gz   scripts/run_reflexive.py --tasks ptrue_uqlm (uqlm PTrueScorer prompts)
  <model>.judge_continuous.jsonl.gz  scripts/run_reflexive.py --tasks judge_continuous (optional)
  uq/<model>.scores.csv.gz      scripts/score_uq.py, for the keys (scheme, id, dup)
  table/grades.<judge>.jsonl.gz the newest shared judge file, for "correct" (else
                                grades/<model>.gemini.jsonl, as scripts/export_results.py)
Every call judged the original answer under that answer's own condition and key.
A rerun keeps reflexive values already in <model>.scores.csv.gz for rows whose inputs are absent
(GumbelSoft was scored on the GPU machine, and its reflexive files were not copied back).

Scores (confidences, higher = more likely correct):
  verb_2s          verbalised 2S: the stated probability, lenient parse: the first number in the
                   reply, with or without "Probability:", as a fraction (0.95), 0/1, or a
                   percentage (95%); NaN if none in [0, 1]
  verb_2s_strict   the same with LM-Polygraph's own regex, r"Probability: (\\d+\\.\\d+)" (misses
                   bare numbers, which Qwen and Llama mostly give)
  judge_cont       UQLM's continuous self-judge (Chauhan et al.): the first number in the reply, read
                   as a 0-100 confidence and divided by 100; NaN if none in [0, 100]. Empty if the
                   judge_continuous file is absent
  ptrue_p, ptrue_q uqlm's P(True): probability of the first generated token if it is "True",
                   1 minus it if "False", NaN otherwise; under p (the clean distribution after top-k) and
                   q (what the token was drawn from, with the watermark)
  ptrue_norm_p/_q  P(True) normalised over the verdict: mass of the first-token candidates that
                   are "True" tokens over that of "True" plus "False" tokens (top-50 candidates)

The reflexive pass loaded originals keyed by (id, scheme), so for an id that occurs twice in the
prompts file (TriviaQA) it judged the last occurrence: scores go to the highest dup of that id.

Outputs in results/<dataset>/uq/: <model>.reflexive_scores.csv.gz and reflexive_auroc.csv (AUROC
per model, scheme and scorer on the graded rows, with the rate of missing scores). The six score
columns are also merged into <model>.scores.csv.gz (score_uq.py's file as first written is kept in
uq/backup/). score_uq.py rewrites that file from scratch, so run this script again after it.
"""
import argparse
import collections
import gzip
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermarking.vllm_backend import load_row  # noqa: E402

STRICT = re.compile(r"Probability: (\d+\.\d+)")
NUMBER = re.compile(r"(?<![\d./])(\d*\.\d+|\d+)(?![\d/])\s*(%?)")
SCORERS = ["verb_2s", "verb_2s_strict", "judge_cont", "ptrue_p", "ptrue_q", "ptrue_norm_p", "ptrue_norm_q"]


def verb_lenient(text):
    m = NUMBER.search(text)
    if not m:
        return math.nan
    x = float(m.group(1)) / (100 if m.group(2) else 1)
    return x if 0 <= x <= 1 else math.nan


def judge_cont(text):
    """UQLM continuous judge: the first number of the reply on its 0-100 scale, as a fraction."""
    m = NUMBER.search(text)
    if not m:
        return math.nan
    x = float(m.group(1))
    return x / 100 if 0 <= x <= 100 else math.nan


def verb_strict(text):
    m = STRICT.search(text)
    return float(m.group(1)) if m else math.nan


def verdict_ids(rows):
    """First-token ids the model used for True and for False (from replies that start with them)."""
    true, false = set(), set()
    for r in rows:
        t = r["text"].strip().lower()
        if r["token_ids"]:
            (true if t.startswith("true") else false if t.startswith("false") else set()).add(r["token_ids"][0])
    return true, false


def ptrue_scores(row, true_ids, false_ids):
    gen = load_row(row)
    if not gen.steps:
        return {k: math.nan for k in ("ptrue_p", "ptrue_q", "ptrue_norm_p", "ptrue_norm_q")}
    step = gen.steps[0]
    ids = step.candidate_ids or [int(c) for c in step.candidates]
    out = {}
    for view, logp in (("p", step.logp_clean), ("q", step.logp_wm)):
        prob = np.exp(np.asarray(logp, dtype=float))
        first = row["text"].strip().lower()
        chosen = prob[step.chosen]
        out[f"ptrue_{view}"] = chosen if first.startswith("true") else 1 - chosen if first.startswith("false") else math.nan
        pt = sum(p for i, p in zip(ids, prob) if i in true_ids)
        pf = sum(p for i, p in zip(ids, prob) if i in false_ids)
        out[f"ptrue_norm_{view}"] = pt / (pt + pf) if pt + pf > 0 else math.nan
    return out


def jsonl(*paths):
    """The rows of every gzipped JSON-lines file in `paths` that exists, in order."""
    for path in paths:
        if path.exists():
            yield from map(json.loads, gzip.open(path, "rt"))


def judged_dup(scores):
    """(scheme, id) -> the dup the reflexive pass judged: the last occurrence."""
    return scores.groupby(["scheme", "id"]).dup.max().to_dict()


def auroc(y, s):
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    if len(set(y)) < 2:
        return math.nan
    r = pd.Series(s).rank().to_numpy()  # average ranks for ties
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def labels(res, stem):
    """{(scheme, id, dup): 0/1}, as scripts/export_results.py reads them: the newest shared judge
    file results/<dataset>/table/grades.<judge>.jsonl.gz (all models), else the per-model file
    results/<dataset>/grades/<model>.gemini.jsonl."""
    shared = sorted((res / "table").glob("grades.*.jsonl.gz"), key=lambda f: f.stat().st_mtime)
    if shared:
        model = stem.replace("__", "/")
        rows = (g for g in map(json.loads, gzip.open(shared[-1], "rt")) if g["model"] == model)
    else:
        path = res / "grades" / f"{stem}.gemini.jsonl"
        rows = map(json.loads, open(path)) if path.exists() else ()
    return {(g["scheme"] or "none", str(g["id"]), g["dup"]): g["correct"] for g in rows if g["correct"] is not None}


def merge_into_scores(sfile, scores):
    """Add the reflexive columns to score_uq.py's <model>.scores.csv.gz (replacing values already
    there where this run has one), joined on (scheme, id, dup). The first time, the file as score_uq.py wrote it is kept
    in uq/backup/."""
    backup = sfile.parent / "backup" / sfile.name
    if not backup.exists():
        backup.parent.mkdir(exist_ok=True)
        backup.write_bytes(sfile.read_bytes())
    full = pd.read_csv(sfile, dtype={"id": str})
    old = full[["scheme", "id", "dup"] + [c for c in SCORERS if c in full.columns]]
    full = full.drop(columns=[c for c in SCORERS if c in full.columns])
    merged = full.merge(scores[["scheme", "id", "dup"] + SCORERS], on=["scheme", "id", "dup"], how="left")
    assert len(merged) == len(full), "duplicate keys in the reflexive scores"
    # Keep a value already in the file where this run has none (e.g. GumbelSoft rows scored on the GPU
    # machine, whose reflexive inputs are not copied here).
    prev = merged[["scheme", "id", "dup"]].merge(old, on=["scheme", "id", "dup"], how="left")
    for c in SCORERS:
        if c in prev.columns:
            merged[c] = merged[c].where(merged[c].notna(), prev[c].to_numpy())
    merged.to_csv(sfile, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    res = ROOT / "results" / args.dataset
    tables = []
    for sfile in sorted((res / "uq").glob("*.scores.csv.gz")):
        model = sfile.name.removesuffix(".scores.csv.gz")
        base = pd.read_csv(sfile, usecols=["model", "scheme", "id", "dup", "correct"], dtype={"id": str})
        label = labels(res, model)  # read fresh: grades added after scoring are picked up
        if label:
            base["correct"] = [label.get((s, i, d), np.nan) for s, i, d in zip(base.scheme, base.id, base.dup)]
        dups = judged_dup(base)
        out = {}
        for r in jsonl(res / f"{model}.reflexive.jsonl.gz"):
            if r["task"] == "verb_2s" and r["variant"] == "fixed" and r["scheme"] == r["answer_scheme"]:
                s = r["scheme"] or "none"
                out.setdefault((s, r["id"], dups[(s, r["id"])]), {}).update(
                    verb_2s=verb_lenient(r["text"]), verb_2s_strict=verb_strict(r["text"]))
        cont = res / f"{model}.judge_continuous.jsonl.gz"
        if cont.exists():
            for line in gzip.open(cont, "rt"):
                r = json.loads(line)
                if r["task"] == "judge_continuous" and r["variant"] == "fixed" and r["scheme"] == r["answer_scheme"]:
                    s = r["scheme"] or "none"
                    if (s, r["id"]) in dups:
                        out.setdefault((s, r["id"], dups[(s, r["id"])]), {})["judge_cont"] = judge_cont(r["text"])
        prow = list(jsonl(res / f"{model}.ptrue_uqlm.jsonl.gz"))
        true_ids, false_ids = verdict_ids(prow)
        for r in prow:
            s = r["scheme"] or "none"
            out.setdefault((s, r["id"], dups[(s, r["id"])]), {}).update(ptrue_scores(r, true_ids, false_ids))
        scores = pd.DataFrame([{"scheme": k[0], "id": k[1], "dup": k[2], **v} for k, v in out.items()])
        scores = scores.reindex(columns=["scheme", "id", "dup"] + SCORERS)  # judge_cont empty without its file
        df = base.merge(scores, on=["scheme", "id", "dup"], how="left")
        df.to_csv(res / "uq" / f"{model}.reflexive_scores.csv.gz", index=False)
        merge_into_scores(sfile, scores)
        for scheme, d in df.groupby("scheme"):
            g = d[d.correct.notna()]
            for c in SCORERS:
                tables.append({"model": model, "scheme": scheme, "scorer": c, "n": len(g),
                               "missing": float(g[c].isna().mean()) if len(g) else math.nan,
                               "auroc": auroc(g.correct.to_numpy(int), g[c].to_numpy(float)) if len(g) else math.nan})
        print(f"{args.dataset} {model}: {len(scores)} judged originals; true ids {sorted(true_ids)}, "
              f"false ids {sorted(false_ids)}", flush=True)
    tab = pd.DataFrame(tables)
    tab.to_csv(res / "uq" / "reflexive_auroc.csv", index=False)
    print(f"wrote {res / 'uq' / 'reflexive_auroc.csv'} ({len(tab)} rows)")


if __name__ == "__main__":
    main()
