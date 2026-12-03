"""One row per (model, scheme, question): the text in JSON lines, the label and the scores in Parquet.

    python scripts/export_results.py                      # every dataset with results/<dataset>/uq scores
    python scripts/export_results.py --datasets triviaqa nq_open
    python scripts/export_results.py --text-only --models Qwen__Qwen3-8B microsoft__phi-4   # no scores needed

Writes, per dataset, to results/<dataset>/table/:
  text.jsonl.gz    {model, scheme, id, dup, question, prompt, response, answers, meta}
  scores.parquet   model, scheme, id, dup, correct, then every confidence score of scripts/score_uq.py
The two files share the key (model, scheme, id, dup) and the same row order. "dup" numbers repeated
occurrences of a question in the prompt file (TriviaQA lists 29 questions twice, each with its own
response). "response" is the original response (variant "fixed", sample 0). "correct" is the judge
label from results/<dataset>/table/grades.<judge>.jsonl.gz (all models in one file; the newest
such file if there are several), else from results/<dataset>/grades/<model>.gemini.jsonl. It is
read fresh here (so grades added after scoring are picked up), and empty where the response is
not graded yet. "scheme" is "none" for the
unwatermarked condition. GumbelSoft was run separately: its original responses are read from
results/gumbelsoft/<dataset>/<model>.jsonl.gz (its answer files) when present.
"""
import argparse
import collections
import gzip
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["model", "scheme", "id", "dup"]


def question_of(prompt):
    m = re.search(r"\n\n(?:Question|Problem):\s*(.*)\Z", prompt, re.S)
    return m.group(1).strip() if m else prompt


def items_by_key(path):
    """{(id, dup): item} in prompt-file order."""
    seen, out = collections.Counter(), {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            item = json.loads(line)
            out[(item["id"], seen[item["id"]])] = item
            seen[item["id"]] += 1
    return out


def originals(path):
    """{(scheme, id, dup): (model name, response text)} from the answer pass."""
    seen, out = collections.Counter(), {}
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["variant"] == "fixed" and r["sample"] == 0:
                c = (r["scheme"], r["id"])
                out[(r["scheme"] or "none", r["id"], seen[c])] = (r["model"], r["text"])
                seen[c] += 1
    return out


def labels(res, stem, model):
    """{(scheme, id, dup): 0/1} for one model: the shared judge file if there is one, else the
    per-model Gemini file."""
    shared = sorted((res / "table").glob("grades.*.jsonl.gz"), key=lambda f: f.stat().st_mtime)
    if shared:
        rows = (json.loads(line) for line in gzip.open(shared[-1], "rt"))
        rows = (g for g in rows if g["model"] == model)
    else:
        path = res / "grades" / f"{stem}.gemini.jsonl"
        rows = (json.loads(line) for line in open(path)) if path.exists() else ()
    return {(g["scheme"] or "none", str(g["id"]), g["dup"]): g["correct"] for g in rows if g["correct"] is not None}


def text_row(item, model, key, response):
    prompt = item["messages"][-1]["content"]
    return {"model": model, "scheme": key[0], "id": key[1], "dup": int(key[2]),
            "question": question_of(prompt), "prompt": prompt, "response": response,
            "answers": item["answers"], "meta": item.get("meta", {})}


def write_text(out_dir, texts):
    out_dir.mkdir(exist_ok=True)
    with gzip.open(out_dir / "text.jsonl.gz", "wt", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")


def export_text(dataset, prompts, models):
    """text.jsonl.gz only, straight from the answer pass of `models` (those present)."""
    res = ROOT / "results" / dataset
    items = items_by_key(prompts or ROOT / "data" / f"{dataset}_1000.jsonl")
    texts = []
    for stem in models:
        path = res / f"{stem}.jsonl.gz"
        if not path.exists():
            continue
        orig = originals(path)
        texts += [text_row(items[(k[1], k[2])], model, k, text) for k, (model, text) in orig.items()]
        print(f"{dataset} {stem}: {len(orig)} rows", flush=True)
    if texts:
        write_text(res / "table", texts)
        print(f"{dataset}: wrote {res / 'table'}/text.jsonl.gz ({len(texts)} rows)")


def export(dataset, prompts):
    res = ROOT / "results" / dataset
    items = items_by_key(prompts or ROOT / "data" / f"{dataset}_1000.jsonl")
    score_files = sorted((res / "uq").glob("*.scores.csv.gz"))
    if not score_files:
        print(f"{dataset}: no scores in {res / 'uq'}, skipped")
        return
    out_dir = res / "table"
    out_dir.mkdir(exist_ok=True)
    frames, texts = [], []
    for sf in score_files:
        stem = sf.name[: -len(".scores.csv.gz")]
        df = pd.read_csv(sf).drop(columns=["correct"], errors="ignore")
        orig = originals(res / f"{stem}.jsonl.gz")
        extra = ROOT / "results" / "gumbelsoft" / dataset / f"{stem}.jsonl.gz"
        if extra.exists():  # GumbelSoft, run after the other schemes in its own answer files
            orig |= originals(extra)
        keys = list(zip(df.scheme, df.id.astype(str), df.dup))
        df["id"] = df.id.astype(str)
        df["model"] = [orig[k][0] for k in keys]
        lab = labels(res, stem, df.model.iloc[0])
        df.insert(4, "correct", pd.array([lab.get(k) for k in keys], dtype="Int8"))
        texts += [text_row(items[(k[1], k[2])], model, k, orig[k][1]) for k, model in zip(keys, df.model)]
        frames.append(df)
        print(f"{dataset} {stem}: {len(df)} rows, {int(df.correct.notna().sum())} graded", flush=True)
    scores = pd.concat(frames, ignore_index=True)
    scores = scores[KEY + ["correct"] + [c for c in scores.columns if c not in KEY + ["correct"]]]
    scores.to_parquet(out_dir / "scores.parquet", index=False)
    write_text(out_dir, texts)
    print(f"{dataset}: wrote {out_dir}/scores.parquet and text.jsonl.gz ({len(scores)} rows, "
          f"{scores.shape[1] - len(KEY) - 1} score columns)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--prompts", default=None, help="prompt file (one dataset only); default data/<dataset>_1000.jsonl")
    p.add_argument("--text-only", action="store_true", help="write text.jsonl.gz only, from the answer pass")
    p.add_argument("--models", nargs="+", default=None, help="with --text-only: model file stems")
    args = p.parse_args()
    if args.text_only:
        if not args.models:
            p.error("--text-only needs --models")
        datasets = args.datasets or sorted(d.name for d in (ROOT / "results").iterdir()
                                           if (ROOT / "data" / f"{d.name}_1000.jsonl").exists())
        for d in datasets:
            export_text(d, args.prompts, args.models)
        return
    datasets = args.datasets or sorted(d.parent.name for d in (ROOT / "results").glob("*/uq"))
    for d in datasets:
        export(d, args.prompts)


if __name__ == "__main__":
    main()
