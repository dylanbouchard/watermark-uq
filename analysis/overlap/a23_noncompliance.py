"""2.3 Noncompliance selection bias, from results/<ds>/table/scores.parquet (existing runs).
(a) noncompliance rate (share of the 5 salted samples that did not echo the salt) by the
    correctness label of the original response;
(b) AUROC of salted and fresh-key consistency scorers on all questions vs on the eligible
    questions whose 5 salted samples all complied (equal sample counts across conditions)."""
import pandas as pd, numpy as np, sys
def auroc(s, y):
    m = ~(np.isnan(s) | np.isnan(y)); s, y = s[m], y[m]
    if y.sum() in (0, len(y)): return np.nan
    r = pd.Series(s).rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
SC = ["se_discrete", "noncontra", "eigv", "cosine"]
rows_a, rows_b = [], []
for ds in ["triviaqa", "nq_open", "popqa", "gsm_plus"]:
    RES = sys.argv[2] if len(sys.argv) > 2 else "results"
    d = pd.read_parquet(f"{RES}/{ds}/table/scores.parquet")
    d = d[d.correct.notna()]
    for (model, scheme), g in d.groupby(["model", "scheme"]):
        nc = 1 - g["salted.n"] / 5
        rows_a.append(dict(dataset=ds, model=model.split("/")[-1], scheme=scheme,
                           nc_correct=nc[g.correct == 1].mean(), nc_incorrect=nc[g.correct == 0].mean(),
                           eligible=(g["salted.n"] == 5).mean(), acc_all=g.correct.mean(),
                           acc_eligible=g.correct[g["salted.n"] == 5].mean()))
        e = g[g["salted.n"] == 5]
        y_all, y_e = g.correct.to_numpy(float), e.correct.to_numpy(float)
        for sc in SC:
            rows_b.append(dict(dataset=ds, model=model.split("/")[-1], scheme=scheme, scorer=sc,
                salted_all=auroc(g[f"salted.{sc}"].to_numpy(float), y_all),
                salted_elig=auroc(e[f"salted.{sc}"].to_numpy(float), y_e),
                fresh_all=auroc(g[f"fresh.{sc}"].to_numpy(float), y_all),
                fresh_elig=auroc(e[f"fresh.{sc}"].to_numpy(float), y_e),
                fixed_all=auroc(g[f"fixed.{sc}"].to_numpy(float), y_all),
                fixed_elig=auroc(e[f"fixed.{sc}"].to_numpy(float), y_e)))
a, b = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
a.to_csv(sys.argv[1] + "/a23_rates.csv", index=False); b.to_csv(sys.argv[1] + "/a23_auroc.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print("== noncompliance by label, mean over schemes (%)")
t = a.groupby(["dataset", "model"])[["nc_correct", "nc_incorrect", "eligible", "acc_all", "acc_eligible"]].mean() * 100
print(t.round(1).to_string())
b["d_salt_fresh_all"] = b.salted_all - b.fresh_all; b["d_salt_fresh_elig"] = b.salted_elig - b.fresh_elig
b["d_salt_fixed_all"] = b.salted_all - b.fixed_all; b["d_salt_fixed_elig"] = b.salted_elig - b.fixed_elig
print("== AUROC salted - fresh and salted - fixed, all vs eligible, mean over 4 scorers and datasets")
cols = ["d_salt_fresh_all", "d_salt_fresh_elig", "d_salt_fixed_all", "d_salt_fixed_elig"]
print(b.groupby(["model", "scheme"])[cols].mean().round(3).to_string())
print("== Llama by dataset (mean over scorers, schemes SynthID/GumbelSoft)")
l = b[b.model.str.contains("Llama") & b.scheme.isin(["SynthID", "GumbelSoft"])]
print(l.groupby(["dataset", "scheme"])[["salted_all", "salted_elig", "fresh_all", "fresh_elig"] + cols].mean().round(3).to_string())
