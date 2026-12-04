"""Event E tables (items 4 and 5 of analyze.py) from a chosen per-question file kind, with the same
aggregation as analyze.py, plus the quantities quoted in the appendix text.

  t4_E_by_model{SUF}.csv      per dataset and model, mean over DiPmark, SynthID, GumbelSoft
  t4_E_summary{SUF}.csv       min to max over models per dataset, and pooled per-question rate
  t5_E_by_distinct{SUF}.csv   split by distinct final salt tokens, pooled over models
  t5_E_distinct_by_model_scheme{SUF}.csv   per-question rate on distinct-token questions, per dataset, model, scheme
  E_text_quantities{SUF}.txt  the rates quoted in the appendix text

Usage: analyze_E_salted.py PER_FILE_DIR KIND TABLES_DIR SUFFIX
  KIND E       -> pass_v2.py outputs (old count)
  KIND Esalted -> pass_E_salted.py outputs (all salted positions)"""
import glob, os, sys
import pandas as pd

PF, KIND, T, SUF = sys.argv[1:5]
os.makedirs(T, exist_ok=True)
DSN = {"factscore_100w": "factscore"}; E_SCHEMES = ["DiPmark", "SynthID", "GumbelSoft"]
out = []
for f in sorted(glob.glob(f"{PF}/*.{KIND}.csv.gz")):
    name = os.path.basename(f)[: -len(f".{KIND}.csv.gz")]
    d, m = name.split("__", 1)
    x = pd.read_csv(f, keep_default_na=False, dtype={"id": str})
    x["ds"] = DSN.get(d.replace("gumbelsoft_", ""), d.replace("gumbelsoft_", "")); x["model"] = m.split("__")[-1]
    out.append(x)
E = pd.concat(out, ignore_index=True)

def erates(x):
    c = x[x.samp_n > 0]
    return pd.Series(dict(question=100 * (c.samp_hit > 0).mean(), sample=100 * c.samp_hit.sum() / c.samp_n.sum(),
                          position=100 * c.pos_hit.sum() / c.pos_n.sum(), questions=len(c),
                          pos_n=c.pos_n.sum(), pos_hit=c.pos_hit.sum()))
e = E[E.scheme.isin(E_SCHEMES)]
by_ms = e.groupby(["ds", "model", "scheme"]).apply(erates, include_groups=False)
t4m = by_ms.groupby(["ds", "model"]).mean().reset_index()
t4m.to_csv(f"{T}/t4_E_by_model{SUF}.csv", index=False)
t4 = t4m.groupby("ds")[["question", "sample", "position"]].agg(["min", "max"])
t4.columns = [f"{a}_{b}" for a, b in t4.columns]; t4 = t4.reset_index()
allq = e.groupby("ds").apply(erates, include_groups=False)[["question"]].rename(columns={"question": "question_pooled"})
t4 = t4.merge(allq.reset_index(), on="ds"); t4.to_csv(f"{T}/t4_E_summary{SUF}.csv", index=False)

rows = []
for ds in sorted(e.ds.unique()):
    for flag in ["dist_tok", "dist_char"]:
        for v in [1, 0]:
            x = e[(e.ds == ds) & (e[flag] == v)]
            r = erates(x).to_dict(); r.update(dataset=ds, flag=flag, value=v, share_of_questions=100 * len(x) / len(e[e.ds == ds]))
            rows.append(r)
t5e = pd.DataFrame(rows)[["dataset", "flag", "value", "share_of_questions", "question", "sample", "position", "questions"]]
t5e.to_csv(f"{T}/t5_E_by_distinct{SUF}.csv", index=False)

dms = e[e.dist_tok == 1].groupby(["ds", "model", "scheme"]).apply(erates, include_groups=False).reset_index()
dms.to_csv(f"{T}/t5_E_distinct_by_model_scheme{SUF}.csv", index=False)

short = t4m[t4m.ds != "factscore"]; fs = t4m[t4m.ds == "factscore"]
dt = t5e[t5e.flag == "dist_tok"]
ratio = t4m.question / t4m["sample"]
lines = [
    f"per-question rate, short-form datasets, min-max over models and datasets: {short.question.min():.2f} to {short.question.max():.2f}",
    f"per-question rate, FActScore, max over models: {fs.question.max():.2f}",
    f"distinct final tokens, per-question rate pooled over models, max over datasets: {dt[dt.value == 1].question.max():.2f}",
    f"distinct final tokens, per-question rate, max over dataset x model x scheme: {dms.question.max():.2f}",
    f"shared final token, per-question rate pooled over models, min-max over datasets: {dt[dt.value == 0].question.min():.2f} to {dt[dt.value == 0].question.max():.2f}",
    f"share of questions with distinct final tokens, min-max over datasets: {dt[dt.value == 1].share_of_questions.min():.2f} to {dt[dt.value == 1].share_of_questions.max():.2f}",
    f"per-question / per-sample rate (scheme-averaged), min-max over dataset x model: {ratio.min():.2f} to {ratio.max():.2f}",
    f"  same, short-form only: {ratio[t4m.ds != 'factscore'].min():.2f} to {ratio[t4m.ds != 'factscore'].max():.2f}",
    f"  same, TriviaQA only: {ratio[t4m.ds == 'triviaqa'].min():.2f} to {ratio[t4m.ds == 'triviaqa'].max():.2f}",
    f"origin positions counted (all schemes in E_SCHEMES, all datasets): {int(by_ms.pos_n.sum())}, hits: {int(by_ms.pos_hit.sum())}",
]
open(f"{T}/E_text_quantities{SUF}.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print(t4.round(1).to_string(index=False))
print(t5e[t5e.flag == "dist_tok"].round(1).to_string(index=False))
print(t4m[t4m.ds == "triviaqa"].round(1).to_string(index=False))
