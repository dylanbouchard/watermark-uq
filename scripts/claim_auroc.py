"""Claim-level AUROC of claim-response entailment (uqlm UnitResponseScorer / LUQ) per condition.

    python scripts/claim_auroc.py results/factscore_100w --models Qwen__Qwen3-8B

Labels: <model>.claim_grades.jsonl.gz (scripts/grade_claims.py; supported = 1).
Scores: <model>.claim_nli.jsonl.gz (scripts/claim_nli.py), per claim averaged over the sampled
responses of one variant (fixed / fresh / salted / persent) or all of them ("all"):
    entail     = mean e
    noncontra  = mean (1 - c)
    contrasted = mean e / (e + c)
AUROC is computed over all claims of a condition; delta = AUROC(scheme) - AUROC(none).
Writes <dir>/uq/claim_auroc.csv.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_uq import auroc  # noqa: E402

VARIANTS = ("fixed", "fresh", "salted", "persent", "all")
SCHEMES = ["none", "KGW", "DiPmark", "Gumbel", "GumbelSoft", "SynthID"]


def load(res, model):
    grades = {(g["id"], g["scheme"] or "none"): g for g in
              (json.loads(l) for l in gzip.open(res / f"{model}.claim_grades.jsonl.gz", "rt"))}
    rows = []
    for line in gzip.open(res / f"{model}.claim_nli.jsonl.gz", "rt"):
        r = json.loads(line)
        scheme = r["scheme"] or "none"
        g = grades.get((r["id"], scheme))
        if g is None or not r["claims"]:
            continue
        assert g["claims"] == r["claims"], (r["id"], scheme)
        P = np.asarray(r["probs"], dtype=np.float64)  # claims x samples x [c, n, e]
        var = np.array([s["variant"] for s in r["samples"]])
        for i in range(len(r["claims"])):
            row = {"id": r["id"], "scheme": scheme, "claim_index": i, "supported": int(g["supported"][i])}
            for v in VARIANTS:
                m = np.ones(len(var), bool) if v == "all" else var == v
                if not m.any():
                    continue
                c, e = P[i, m, 0], P[i, m, 2]
                row[f"{v}.entail"] = e.mean()
                row[f"{v}.noncontra"] = (1 - c).mean()
                row[f"{v}.contrasted"] = (e / (e + c)).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def table(df, model):
    cols = [c for c in df.columns if "." in c]
    base = df[df.scheme == "none"]
    out = []
    for scheme in SCHEMES:
        ds = df[df.scheme == scheme]
        if ds.empty:
            continue
        for c in cols:
            if ds[c].isna().all():
                continue
            a = auroc(ds.supported, ds[c])
            rec = {"model": model, "scheme": scheme, "scorer": c, "n_claims": int(ds[c].notna().sum()),
                   "n_questions": ds.id.nunique(), "frac_supported": ds.supported.mean(), "auroc": a}
            if scheme != "none" and c in base:
                rec["delta"] = a - auroc(base.supported, base[c])
            out.append(rec)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--models", nargs="+", default=None, help="default: every model with claim_grades")
    args = p.parse_args()
    res = Path(args.dir)
    models = args.models or sorted(f.name[: -len(".claim_grades.jsonl.gz")]
                                   for f in res.glob("*.claim_grades.jsonl.gz"))
    tabs = []
    for m in models:
        df = load(res, m)
        print(f"{m}: {len(df)} graded claims over {df.id.nunique()} questions", flush=True)
        tabs.append(table(df, m))
    tab = pd.concat(tabs, ignore_index=True)
    (res / "uq").mkdir(exist_ok=True)
    tab.to_csv(res / "uq" / "claim_auroc.csv", index=False)
    print(f"wrote {res / 'uq' / 'claim_auroc.csv'}")
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
