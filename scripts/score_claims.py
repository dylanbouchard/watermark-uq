"""Claim-level scores for the long-form dataset, stored like the short-form score files: one row per
claim of every original response, with its label and every claim-level confidence score.

    PYTHONPATH=src python scripts/score_claims.py                 # results/factscore_100w, every model

Scores come from the same functions as the claim-level AUROC (scripts/claim_auroc.py and
scripts/claim_reflexive_auroc.py), so the files and the paper's FActScore table agree:
  V.entail, V.noncontra, V.contrasted   claim-response entailment over sample set V in
                                        {fixed, fresh, salted, all} (NLI, deberta-large-mnli)
  ptrue_p, ptrue_q                      claim-level P(True), normalised over True/False, under p / q
  verb                                  claim-level verbalised confidence (NaN if unparseable)
Label: supported (1/0), from the Wikipedia grading (scripts/grade_claims.py).

Writes, per model, results/<dataset>/uq/<model>.claim_scores.csv.gz, and for all models (tracked in
git, like the short-form tables) results/<dataset>/table/:
  claim_scores.parquet   model, scheme, id, claim_index, claim, supported, then every score
  text.jsonl.gz          {model, scheme, id, entity, prompt, response, claims}: one row per original
  grades.<judge>.jsonl.gz  one row per claim: {model, scheme, id, claim_index, claim, supported,
                         verdict (the judge's raw reply), judge, source, wiki_revid}
  claim_auroc.<judge>.parquet  claim-level AUROC per model, scheme and scorer (uq/claim_auroc.csv
                         and uq/claim_reflexive_auroc.csv, as in the paper's FActScore table)
--tables-only rebuilds the table folder from the per-model files without rescoring.
GumbelSoft was run after the other schemes, in results/gumbelsoft/<dataset>/ (same file layout); its
rows are scored there and added to every file above.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import claim_auroc  # noqa: E402
import claim_reflexive_auroc  # noqa: E402

KEY = ["model", "scheme", "id", "claim_index"]
JUDGE = "gemini-3.5-flash-lite"  # scripts/grade_claims.py default model
MODELS = ["Qwen__Qwen3-8B", "google__gemma-4-12B-it", "meta-llama__Llama-3.1-8B-Instruct", "microsoft__phi-4",
          "nvidia__NVIDIA-Nemotron-Nano-9B-v2"]


def model_scores(res, stem):
    nli = claim_auroc.load(res, stem)
    refl = claim_reflexive_auroc.load(res, stem)
    df = nli.merge(refl, on=["id", "scheme", "claim_index", "supported"], how="outer", validate="one_to_one")
    claims = {(g["id"], g["scheme"] or "none"): g["claims"]
              for g in map(json.loads, gzip.open(res / f"{stem}.claim_grades.jsonl.gz", "rt"))}
    df["model"] = stem.replace("__", "/", 1)
    df["claim"] = [claims[(i, s)][c] for i, s, c in zip(df.id, df.scheme, df.claim_index)]
    df = df[KEY + ["claim", "supported"] + [c for c in df.columns if c not in KEY + ["claim", "supported"]]]
    order = {s: k for k, s in enumerate(claim_auroc.SCHEMES)}
    return df.sort_values(["scheme", "id", "claim_index"], key=lambda c: c.map(order) if c.name == "scheme" else c,
                          kind="stable").reset_index(drop=True)


def text_rows(res, stem, prompts):
    claims = {(g["id"], g["scheme"] or "none"): g["claims"]
              for g in map(json.loads, gzip.open(res / f"{stem}.claim_grades.jsonl.gz", "rt"))}
    for line in gzip.open(res / f"{stem}.jsonl.gz", "rt"):
        r = json.loads(line)
        if r["variant"] == "fixed" and r["sample"] == 0:
            s = r["scheme"] or "none"
            item = prompts[r["id"]]
            yield {"model": stem.replace("__", "/", 1), "scheme": s, "id": r["id"], "entity": item["meta"]["entity"],
                   "prompt": item["messages"][-1]["content"], "response": r["text"], "claims": claims.get((r["id"], s), [])}


def grade_rows(res, stem, prompts):
    for g in map(json.loads, gzip.open(res / f"{stem}.claim_grades.jsonl.gz", "rt")):
        s = g["scheme"] or "none"
        for i, (claim, sup, raw) in enumerate(zip(g["claims"], g["supported"], g["raw"])):
            yield {"model": stem.replace("__", "/", 1), "scheme": s, "id": g["id"], "claim_index": i, "claim": claim,
                   "supported": None if sup is None else int(sup), "verdict": raw, "judge": JUDGE,
                   "source": "wikipedia", "wiki_revid": prompts[g["id"]]["meta"].get("revid")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="factscore_100w")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--tables-only", action="store_true", help="reuse uq/<model>.claim_scores.csv.gz")
    args = ap.parse_args()
    res = ROOT / "results" / args.dataset
    gs = ROOT / "results" / "gumbelsoft" / args.dataset  # GumbelSoft, run separately
    (gs / "uq").mkdir(exist_ok=True)
    dirs = [d for d in (res, gs) if d.exists()]
    prompts = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data" / f"{args.dataset}.jsonl")}
    (res / "uq").mkdir(exist_ok=True)
    (res / "table").mkdir(exist_ok=True)
    frames = []
    for stem in args.models:
        parts = []
        for d in dirs:
            if not (d / f"{stem}.claim_grades.jsonl.gz").exists():
                continue
            if args.tables_only:
                df = pd.read_csv(d / "uq" / f"{stem}.claim_scores.csv.gz", dtype={"id": str})
            else:
                df = model_scores(d, stem)
                df.to_csv(d / "uq" / f"{stem}.claim_scores.csv.gz", index=False)
            parts.append(df[df.scheme == "GumbelSoft"] if d == gs else df[df.scheme != "GumbelSoft"])
        df = pd.concat(parts, ignore_index=True)
        frames.append(df)
        print(f"{args.dataset} {stem}: {len(df)} claims, {df.id.nunique()} entities, "
              f"supported {df.supported.mean():.1%}", flush=True)
    allc = pd.concat(frames, ignore_index=True)
    allc.to_parquet(res / "table" / "claim_scores.parquet", index=False)
    with gzip.open(res / "table" / "text.jsonl.gz", "wt", encoding="utf-8") as w:
        for stem in args.models:
            for row in (r for d in dirs for r in text_rows(d, stem, prompts) if (r["scheme"] == "GumbelSoft") == (d == gs)):
                w.write(json.dumps(row, ensure_ascii=False) + "\n")
    n = 0
    with gzip.open(res / "table" / f"grades.{JUDGE}.jsonl.gz", "wt", encoding="utf-8") as w:
        for stem in args.models:
            for row in (r for d in dirs for r in grade_rows(d, stem, prompts) if (r["scheme"] == "GumbelSoft") == (d == gs)):
                w.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    au = pd.concat([pd.read_csv(d / "uq" / f) for d in dirs for f in ("claim_auroc.csv", "claim_reflexive_auroc.csv")
                    if (d / "uq" / f).exists()], ignore_index=True)
    au = au.drop_duplicates(["model", "scheme", "scorer"], keep="last")
    au["model"] = au.model.str.replace("__", "/", n=1)
    au.to_parquet(res / "table" / f"claim_auroc.{JUDGE}.parquet", index=False)
    print(f"wrote {res / 'table' / 'claim_scores.parquet'} ({len(allc)} claims, "
          f"{allc.shape[1] - len(KEY) - 2} score columns), text.jsonl.gz, grades.{JUDGE}.jsonl.gz ({n} claims) "
          f"and claim_auroc.{JUDGE}.parquet ({len(au)} rows)")


if __name__ == "__main__":
    main()
