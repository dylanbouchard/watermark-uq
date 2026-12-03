"""2.3 (continued): the paper's recovery metric, salted AUROC under a scheme minus salted AUROC
without a watermark, on all questions vs on questions whose 5 salted samples complied in BOTH
conditions (same questions and equal sample counts)."""
import pandas as pd, numpy as np, sys
def auroc(s, y):
    m = ~(np.isnan(s) | np.isnan(y)); s, y = s[m], y[m]
    if y.sum() in (0, len(y)): return np.nan
    r = pd.Series(s).rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
SC = ["se_discrete", "noncontra", "eigv", "cosine"]; rows = []
for ds in ["triviaqa", "nq_open", "popqa", "gsm_plus"]:
    RES = sys.argv[2] if len(sys.argv) > 2 else "results"
    d = pd.read_parquet(f"{RES}/{ds}/table/scores.parquet"); d = d[d.correct.notna()]
    for model, gm in d.groupby("model"):
        base = gm[gm.scheme == "none"].set_index(["id", "dup"])
        for scheme in ["KGW", "DiPmark", "SynthID", "GumbelSoft"]:
            w = gm[gm.scheme == scheme].set_index(["id", "dup"])
            both = w.index.intersection(base.index)
            elig = [i for i in both if w.loc[i, "salted.n"] == 5 and base.loc[i, "salted.n"] == 5]
            for sc in SC:
                c = f"salted.{sc}"
                rows.append(dict(dataset=ds, model=model.split("/")[-1], scheme=scheme, scorer=sc, n_elig=len(elig), n_all=len(w),
                    d_all=auroc(w[c].to_numpy(float), w.correct.to_numpy(float)) - auroc(base[c].to_numpy(float), base.correct.to_numpy(float)),
                    d_elig=auroc(w.loc[elig, c].to_numpy(float), w.loc[elig, "correct"].to_numpy(float))
                           - auroc(base.loc[elig, c].to_numpy(float), base.loc[elig, "correct"].to_numpy(float))))
r = pd.DataFrame(rows); r.to_csv(sys.argv[1] + "/a23_recovery.csv", index=False)
pd.set_option("display.width", 200)
print(r.groupby(["model", "scheme"])[["d_all", "d_elig", "n_elig", "n_all"]].mean().round(3).to_string())
print("== overall mean by scheme"); print(r.groupby("scheme")[["d_all", "d_elig"]].mean().round(3).to_string())
