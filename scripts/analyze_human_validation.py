"""Agreement between the Gemini grader and the human annotators on the 400 sampled responses.

Reads results/human_validation/{graded,annotator1,annotator2}.csv, joined on item_id
(not text: a spreadsheet reformatted some cells). Reports, overall and per dataset:
  - each annotator vs the judge (agreement, Cohen's kappa, disagreement direction)
  - annotator vs annotator (inter-annotator agreement, kappa)
  - the judge vs the consensus label, on items where both annotators agree

    python scripts/analyze_human_validation.py
"""
from pathlib import Path

import pandas as pd


def cohen_kappa_score(a, b):
    a, b = pd.Series(a).to_numpy(), pd.Series(b).to_numpy()
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe)

ROOT = Path(__file__).resolve().parents[1]
HV = ROOT / "results" / "human_validation"
DATASETS = ["triviaqa", "nq_open", "popqa", "gsm_plus"]


def load():
    g = pd.read_csv(HV / "graded.csv")[["item_id", "dataset", "gemini_correct"]]
    a1 = pd.read_csv(HV / "annotator1.csv").rename(columns={"human_correct": "a1"})
    a2 = pd.read_csv(HV / "annotator2.csv").rename(columns={"human_correct": "a2"})
    x = g.merge(a1, on="item_id", validate="1:1").merge(a2, on="item_id", validate="1:1")
    assert len(x) == 400 and x[["a1", "a2"]].notna().all().all()
    return x.astype({"a1": int, "a2": int})


def pair(a, b):
    return {"n": len(a), "agree": (a == b).mean(), "kappa": cohen_kappa_score(a, b),
            "n_dis": int((a != b).sum()), "a1_b0": int(((a == 1) & (b == 0)).sum())}


def table(x, a, b):
    rows = {"all": pair(x[a], x[b])}
    for ds in DATASETS:
        s = x[x.dataset == ds]
        rows[ds] = pair(s[a], s[b])
    t = pd.DataFrame(rows).T
    t["agree"] = t.agree.astype(float).round(3)
    t["kappa"] = t.kappa.astype(float).round(3)
    return t.rename(columns={"a1_b0": f"{a}=1,{b}=0"})


def main():
    x = load()
    out = []
    for a, b in [("gemini_correct", "a1"), ("gemini_correct", "a2"), ("a1", "a2")]:
        out.append(f"## {a} vs {b}\n{table(x, a, b).to_string()}\n")

    c = x[x.a1 == x.a2].assign(consensus=lambda s: s.a1)
    out.append(f"## gemini_correct vs consensus (items where both annotators agree, n={len(c)})\n"
               f"{table(c, 'gemini_correct', 'consensus').to_string()}\n")

    dis = x[(x.gemini_correct != x.a1) | (x.gemini_correct != x.a2)]
    out.append("## items where the judge disagrees with at least one annotator\n"
               + dis.sort_values(["dataset", "item_id"]).to_string(index=False))

    text = "\n".join(out)
    print(text)
    (HV / "agreement.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
