"""Sample Gemma responses for human validation of the Gemini grader.

For each short-form dataset, draws N responses the judge graded correct and N graded incorrect from
google/gemma-4-12B-it, pooled over all watermark schemes, with each question used at most once per
dataset. Rows are shuffled so the grade cannot be inferred from position.

Writes results/human_validation/:
  annotate.csv  item_id, dataset, question, answer, llm_response            (for annotators, blind)
  graded.csv    the same rows plus id, scheme, gemini_correct, gemini_verdict, judge

    python scripts/sample_human_validation.py
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["triviaqa", "nq_open", "popqa", "gsm_plus"]
KEYS = ["model", "scheme", "id", "dup"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/gemma-4-12B-it")
    p.add_argument("--judge", default="gemini-3.5-flash-lite")
    p.add_argument("--n", type=int, default=50, help="per grade per dataset")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    parts = []
    for d in DATASETS:
        tab = ROOT / "results" / d / "table"
        text = pd.read_json(tab / "text.jsonl.gz", lines=True, dtype={"id": str})
        grades = pd.read_json(tab / f"grades.{args.judge}.jsonl.gz", lines=True, dtype={"id": str})
        x = text.merge(grades, on=KEYS, validate="1:1")
        x = x[(x.model == args.model) & x.correct.notna()].copy()
        x["correct"] = x.correct.astype(int)
        # one response per question, then N per grade, with no question appearing in both strata
        x = x.sample(frac=1, random_state=args.seed).drop_duplicates("id")
        picked = [x[x.correct == c].head(args.n) for c in (1, 0)]
        for c, s in zip((1, 0), picked):
            if len(s) < args.n:
                raise SystemExit(f"{d}: only {len(s)} rows with correct={c}")
        s = pd.concat(picked)
        s["dataset"] = d
        parts.append(s)

    out = pd.concat(parts).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    out["item_id"] = range(1, len(out) + 1)
    out["answer"] = out.answers.map(lambda a: " | ".join(a))
    out = out.rename(columns={"response": "llm_response", "correct": "gemini_correct",
                              "verdict": "gemini_verdict"})
    out["llm_response"] = out.llm_response.str.strip()

    blind = ["item_id", "dataset", "question", "answer", "llm_response"]
    out_dir = ROOT / "results" / "human_validation"
    out_dir.mkdir(exist_ok=True)
    out[blind].to_csv(out_dir / "annotate.csv", index=False)
    out[blind + ["id", "scheme", "gemini_correct", "gemini_verdict", "judge"]].to_csv(out_dir / "graded.csv", index=False)
    print(out.groupby(["dataset", "gemini_correct"]).size().unstack())
    print("schemes:", out.scheme.value_counts().to_dict())


if __name__ == "__main__":
    main()
