"""Grade and score an API model's answers (scripts/run_anthropic.py): no watermark, no log-probs.

    PYTHONPATH=src python scripts/score_api_model.py --dataset triviaqa \\
        --model anthropic__claude-haiku-5-5

1. Grades the original response (variant "fixed", sample 0) of every question with the judge of
   the paper tables (grade_tables.py: same prompt, request settings and parser).
   -> results/<dataset>/grades/<model>.<judge>.jsonl (resumable)
2. Computes the black-box sampling scorers of score_uq.py (em, nsets, se_discrete, noncontra,
   entail, lexsim, cosine, bertscore, deg, eigv, ecc) for the clean ("fixed") and the
   echoed-salt ("salted") sample sets, 5 samples plus the original each. White-box scorers need
   log-probabilities and are skipped. Reuses the NLI/embedding/BERTScore cache of results/<dataset>/uq.
   -> results/<dataset>/uq/<model>.scores.csv.gz
3. Point AUROC per scorer and sample set, and salted minus clean.
   -> results/<dataset>/uq/<model>.auroc.csv
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from export_results import question_of  # noqa: E402
from grade_gemini import PROMPT, normalize, parse  # noqa: E402
from grade_tables import api_key, ask  # noqa: E402
from score_uq import (Cache, auroc, clusters, entropy, graph_scores, load_answers, norm,  # noqa: E402
                      rouge_l, run_bertscore, run_embed, run_nli, same)

SETS = ("fixed", "salted")


def grade(args, groups, items):
    path = ROOT / "results" / args.dataset / "grades" / f"{args.model}.{args.judge}.jsonl"
    path.parent.mkdir(exist_ok=True)
    done = {}
    if path.exists():
        for line in open(path):
            g = json.loads(line)
            done[(g["id"], g["dup"])] = g
    todo = [(k, g["orig"]) for k, g in groups.items() if (k[1], k[2]) not in done]
    print(f"grading: {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return {k: g["correct"] for k, g in done.items() if g["correct"] is not None}
    key, lock = api_key(), threading.Lock()

    def one(k, orig):
        item = items[(k[1], k[2])]
        prompt = PROMPT.format(question=question_of(item["messages"][-1]["content"]),
                               answers=" | ".join(item["answers"]), response=orig["text"].strip())
        call = ask(key, args.judge, prompt)
        return {"id": k[1], "dup": k[2], "model": args.model, "text": orig["text"],
                "correct": parse(call["verdict"]),
                "exact_match": int(normalize(orig["text"]) in {normalize(a) for a in item["answers"]}),
                "verdict": call["verdict"], "judge": args.judge, "judge_version": call["judge_version"]}

    with open(path, "a") as out, ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(one, k, o) for k, o in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                g = fut.result()
            except Exception as e:  # noqa: BLE001  a rerun picks it up
                print("  error:", e, flush=True)
                continue
            with lock:
                out.write(json.dumps(g) + "\n")
                done[(g["id"], g["dup"])] = g
            if n % 500 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    return {k: g["correct"] for k, g in done.items() if g["correct"] is not None}


def score(args, groups, label):
    out_dir = ROOT / "results" / args.dataset / "uq"
    caches = {k: Cache(out_dir / "cache" / f"{k}.pkl") for k in ("nli", "emb", "bs")}
    nli_pairs, bs_pairs, texts = set(), set(), set()
    for g in groups.values():
        o = g["orig"]["text"].strip()
        for v in SETS:
            all_t = [o] + [r["text"].strip() for r in g[v]]
            texts.update(all_t)
            nli_pairs.update((a, b) for a in all_t for b in all_t if not same(a, b))
            bs_pairs.update((o, t) for t in all_t[1:] if t != o)
    nli = run_nli(nli_pairs, caches["nli"])
    emb = run_embed(texts, caches["emb"])
    bs = run_bertscore(bs_pairs, caches["bs"])

    rows = []
    for (_, qid, dup), g in groups.items():
        o = g["orig"]["text"].strip()
        row = {"model": args.model, "id": qid, "dup": dup, "correct": label.get((qid, dup), np.nan),
               "finish_reason": g["orig"].get("finish_reason")}
        for v in SETS:
            st = [r["text"].strip() for r in g[v]]
            row[f"{v}.n"] = len(st)
            if not st:
                continue
            all_t = [o] + st
            lab = clusters(all_t, nli)
            row[f"{v}.em"] = np.mean([norm(t) == norm(o) for t in st])
            row[f"{v}.nsets"] = -len(set(lab))
            row[f"{v}.se_discrete"] = -entropy(np.bincount(lab))
            row[f"{v}.noncontra"] = np.mean([1 - (nli(o, t)[0] + nli(t, o)[0]) / 2 for t in st])
            row[f"{v}.entail"] = np.mean([(nli(o, t)[2] + nli(t, o)[2]) / 2 for t in st])
            row[f"{v}.lexsim"] = np.mean([rouge_l(o, t) for t in st])
            row[f"{v}.cosine"] = np.mean([float(emb(o) @ emb(t)) for t in st])
            row[f"{v}.bertscore"] = np.mean([bs(o, t) for t in st])
            W = np.array([[1.0 if i == j else (nli(a, b)[2] + nli(b, a)[2]) / 2 for j, b in enumerate(all_t)]
                          for i, a in enumerate(all_t)])
            row[f"{v}.deg"], row[f"{v}.eigv"], row[f"{v}.ecc"] = graph_scores(W)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{args.model}.scores.csv.gz", index=False)
    return df


def auroc_rows(args, df):
    d = df[df.correct.notna()].astype({"correct": int})
    scorers = sorted({c.split(".", 1)[1] for c in d.columns if c.startswith("fixed.") and c != "fixed.n"})
    out = []
    for s in scorers:
        rec = {"dataset": args.dataset, "model": args.model, "scorer": s, "n": len(d), "acc": d.correct.mean()}
        for v in SETS:
            if f"{v}.{s}" in d:  # a run without salted samples has no salted columns
                rec[v] = auroc(d.correct, d[f"{v}.{s}"])
        if "salted" in rec:
            rec["delta"] = rec["salted"] - rec["fixed"]
        out.append(rec)
    tab = pd.DataFrame(out)
    tab.to_csv(ROOT / "results" / args.dataset / "uq" / f"{args.model}.auroc.csv", index=False)
    return tab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", default="anthropic__claude-haiku-5-5")
    p.add_argument("--judge", default="gemini-3.5-flash-lite")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--grade-only", action="store_true")
    args = p.parse_args()

    res = ROOT / "results" / args.dataset
    groups = load_answers(res / f"{args.model}.jsonl.gz")
    items, seen = {}, {}
    for line in open(ROOT / "data" / f"{args.dataset}_1000.jsonl", encoding="utf-8"):
        if line.strip():
            it = json.loads(line)
            seen[it["id"]] = seen.get(it["id"], -1) + 1
            items[(it["id"], seen[it["id"]])] = it
    label = grade(args, groups, items)
    print(f"{args.dataset}: {len(label)} graded, accuracy {np.mean(list(label.values())):.3f}", flush=True)
    if args.grade_only:
        return
    tab = auroc_rows(args, score(args, groups, label))
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
