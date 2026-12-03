"""Claim-level AUROC of the claim reflexive scorers (scripts/run_claim_reflexive.py) per condition.

    PYTHONPATH=src python scripts/claim_reflexive_auroc.py results/factscore_100w --models Qwen__Qwen3-8B

Labels: <model>.claim_grades.jsonl.gz (supported = 1). Scores per claim:
    verb      verbalised confidence phrase of the reply (uqlm phrase matching; NaN if none)
    ptrue_p   P(True) / (P(True) + P(False)) at the verdict's first token under p (the model after
              temperature and top-k; provider view, watermark removed)
    ptrue_q   the same under q (the distribution the verdict was drawn from; user view). Under
              Gumbel q is a point mass on the drawn token, so ptrue_q is the 0/1 verdict.
"True"/"False" token ids are those the model itself emitted as a whole reply "True"/"False".
AUROC over all claims of a condition; delta = AUROC(scheme) - AUROC(none).
Writes <dir>/uq/claim_reflexive_auroc.csv.
"""
import argparse
import collections
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from score_uq import auroc  # noqa: E402
from watermarking.vllm_backend import load_row  # noqa: E402

SCHEMES = ["none", "KGW", "DiPmark", "Gumbel", "GumbelSoft", "SynthID"]


def verdict_ids(rows):
    """Most frequent first token id of replies that are exactly "True" / "False"."""
    seen = {"True": collections.Counter(), "False": collections.Counter()}
    for r in rows:
        t = r["text"].strip().rstrip(".")
        if t in seen and r["token_ids"]:
            seen[t][r["token_ids"][0]] += 1
    return {k: c.most_common(1)[0][0] for k, c in seen.items() if c}


def ptrue(row, ids):
    """(ptrue_p, ptrue_q) at the first generated token."""
    if not row["token_ids"]:
        return math.nan, math.nan
    first = {**row, "token_ids": row["token_ids"][:1], "cand_ids": row["cand_ids"][:1],
             "cand_logp": row["cand_logp"][:1]}
    step = load_row(first).steps[0]
    out = []
    for lp in (step.logp_clean, step.logp_wm):
        pr = {k: 0.0 for k in ids}
        for t, l in zip(step.candidate_ids, lp):
            for k, i in ids.items():
                if t == i:
                    pr[k] = math.exp(l)
        s = pr.get("True", 0.0) + pr.get("False", 0.0)
        out.append(pr.get("True", 0.0) / s if s > 0 else math.nan)
    return tuple(out)


def load(res, model):
    grades = {(g["id"], g["scheme"] or "none"): g for g in
              (json.loads(l) for l in gzip.open(res / f"{model}.claim_grades.jsonl.gz", "rt"))}
    rows = [json.loads(l) for l in gzip.open(res / f"{model}.claim_reflexive.jsonl.gz", "rt")]
    ids = verdict_ids(r for r in rows if r["task"] == "ptrue_claim")
    print(f"  verdict token ids: {ids}", flush=True)
    recs = {}
    for r in rows:
        scheme = r["scheme"] or "none"
        g = grades.get((r["id"], scheme))
        if g is None:
            continue
        i = r["claim_index"]
        assert g["claims"][i] == r["claim"], (r["id"], scheme, i)
        rec = recs.setdefault((r["id"], scheme, i), {"id": r["id"], "scheme": scheme, "claim_index": i,
                                                      "supported": int(g["supported"][i])})
        if r["task"] == "verb_claim":
            rec["verb"] = math.nan if r.get("verb_score") is None else r["verb_score"]
        else:
            rec["ptrue_p"], rec["ptrue_q"] = ptrue(r, ids)
    return pd.DataFrame(list(recs.values()))


def table(df, model):
    cols = ["verb", "ptrue_p", "ptrue_q"]
    base = df[df.scheme == "none"]
    out = []
    for scheme in SCHEMES:
        ds = df[df.scheme == scheme]
        for c in cols:
            if ds.empty or c not in ds or ds[c].isna().all():
                continue
            a = auroc(ds.supported, ds[c])
            rec = {"model": model, "scheme": scheme, "scorer": c, "n_claims": len(ds),
                   "frac_scored": ds[c].notna().mean(), "frac_supported": ds.supported.mean(), "auroc": a}
            if scheme != "none":
                rec["delta"] = a - auroc(base.supported, base[c])
            out.append(rec)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--models", nargs="+", default=None, help="default: every model with grades and claim reflexive")
    args = p.parse_args()
    res = Path(args.dir)
    models = args.models or sorted(f.name[: -len(".claim_grades.jsonl.gz")]
                                   for f in res.glob("*.claim_grades.jsonl.gz")
                                   if (res / f.name.replace("claim_grades", "claim_reflexive")).exists())
    tabs = []
    for m in models:
        print(m, flush=True)
        df = load(res, m)
        print(f"  {len(df)} graded claims", flush=True)
        tabs.append(table(df, m))
    tab = pd.concat(tabs, ignore_index=True)
    (res / "uq").mkdir(exist_ok=True)
    tab.to_csv(res / "uq" / "claim_reflexive_auroc.csv", index=False)
    print(f"wrote {res / 'uq' / 'claim_reflexive_auroc.csv'}")
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
