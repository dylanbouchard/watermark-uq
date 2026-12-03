"""Aggregate the per-question outputs of pass_v2.py into the report tables (CSV in tables/).

  t1_overlap_excess.csv        item 1 (+ item 3 bootstrap): overlap excess against matched baselines
  t2_overlap_by_position.csv   item 2: overlap by answer-position bin
  t4_E_by_model.csv            item 4: event E per dataset and model (mean over DiPmark, SynthID, GumbelSoft)
  t4_E_summary.csv             item 4: min to max over models per dataset, per-question rate first
  t5_E_by_distinct.csv         item 5: E split by whether the question's final salt tokens were distinct
  t5_auroc_distinct.csv        item 5: salted (and fresh, as a control) AUROC on distinct-token questions vs all
  t6_salt.csv                  2.6 salt statistics (length, k, merges, echo, shared final token)

Usage: analyze.py [RESULTS_DIR]   (default results, for the short-form scores.parquet files)"""
import glob, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RES = sys.argv[1] if len(sys.argv) > 1 else "results"
T = f"{HERE}/tables"; os.makedirs(T, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
SHORT = ["triviaqa", "nq_open", "popqa", "gsm_plus"]; DSN = {"factscore_100w": "factscore"}
E_SCHEMES = ["DiPmark", "SynthID", "GumbelSoft"]

def load(kind):
    out = []
    for f in sorted(glob.glob(f"{HERE}/per_file/*.{kind}.csv.gz")):
        name = os.path.basename(f)[: -len(f".{kind}.csv.gz")]
        d, m = name.split("__", 1)
        x = pd.read_csv(f, keep_default_na=False, dtype={"id": str})
        x["ds"] = DSN.get(d.replace("gumbelsoft_", ""), d.replace("gumbelsoft_", "")); x["model"] = m.split("__")[-1]
        out.append(x)
    return pd.concat(out, ignore_index=True)

O, E = load("O"), load("E")
O = O[O.scheme != "KGW"]

# ---------------- item 1 and 3: overlap excess against matched baselines
CONTRASTS = [("salted", "salted", "salted"), ("fixed", "fixed", "fixed"), ("fresh (reference)", "fresh", "fixed")]
rng = np.random.default_rng(0); B = 1000
rows = []
for ds in sorted(O.ds.unique()):
    o = O[O.ds == ds]
    for scheme in ["DiPmark", "SynthID", "GumbelSoft", "Gumbel"]:
        for name, V, Vb in CONTRASTS:
            a = o[(o.scheme == scheme) & (o.V == V)]; b = o[(o.scheme == "None") & (o.V == Vb)]
            if a.empty or b.empty: continue
            share = lambda x: 100 * x.hit.sum() / x.n.sum()
            pm = {m: share(a[a.model == m]) - share(b[b.model == m]) for m in a.model.unique()}
            r = dict(dataset=ds, scheme=scheme, contrast=name, scheme_share=share(a), baseline_share=share(b),
                     excess_pooled=share(a) - share(b), excess_min=min(pm.values()), excess_max=max(pm.values()),
                     n_models=len(pm))
            # question-level bootstrap, pooled over models: resample question keys, paired across conditions
            qa = a.groupby(["id", "dup"])[["n", "hit"]].sum(); qb = b.groupby(["id", "dup"])[["n", "hit"]].sum()
            keys = qa.index.union(qb.index); qa = qa.reindex(keys, fill_value=0); qb = qb.reindex(keys, fill_value=0)
            W = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=B)
            boot = 100 * (W @ qa.hit.to_numpy() / (W @ qa.n.to_numpy()) - W @ qb.hit.to_numpy() / (W @ qb.n.to_numpy()))
            r.update(ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), n_questions=len(keys))
            rows.append(r)
t1 = pd.DataFrame(rows); t1.to_csv(f"{T}/t1_overlap_excess.csv", index=False)
print("== t1 overlap excess (pp)"); print(t1.round(1).to_string(index=False))

# ---------------- item 2: overlap by answer-position bin
O["group"] = np.where(O.ds == "factscore", "factscore", "short-form pooled")
cells = {"salted": ("S", "salted"), "salted, no watermark": ("None", "salted"), "fresh": ("S", "fresh"),
         "fixed": ("S", "fixed"), "fixed, no watermark": ("None", "fixed")}
rows = []
for grp in ["factscore", "short-form pooled"]:
    for scheme in ["SynthID", "GumbelSoft"]:
        for b in ["5-20", "21-50", "51+"]:
            r = dict(group=grp, scheme=scheme, bin=b)
            for c, (sc, V) in cells.items():
                x = O[(O.group == grp) & (O.scheme == (scheme if sc == "S" else "None")) & (O.V == V) & (O.bin == b)]
                r[c] = 100 * x.hit.sum() / max(x.n.sum(), 1); r[f"n {c}"] = int(x.n.sum())
            r["salted excess"] = r["salted"] - r["salted, no watermark"]
            r["fixed excess"] = r["fixed"] - r["fixed, no watermark"]
            rows.append(r)
t2 = pd.DataFrame(rows); t2.to_csv(f"{T}/t2_overlap_by_position.csv", index=False)
print("== t2 overlap by position (%)")
print(t2[["group", "scheme", "bin", "salted", "salted, no watermark", "fresh", "fixed", "salted excess", "fixed excess",
          "n salted", "n salted, no watermark"]].round(1).to_string(index=False))
# per model, salted excess by bin (to check that growth is not one model)
pm = []
for (grp, scheme, m), _ in O[O.scheme.isin(["SynthID", "GumbelSoft"])].groupby(["group", "scheme", "model"]):
    for b in ["5-20", "21-50", "51+"]:
        s = O[(O.group == grp) & (O.model == m) & (O.V == "salted") & (O.bin == b)]
        a, z = s[s.scheme == scheme], s[s.scheme == "None"]
        if a.n.sum() and z.n.sum():
            pm.append(dict(group=grp, scheme=scheme, model=m, bin=b, excess=100 * (a.hit.sum() / a.n.sum() - z.hit.sum() / z.n.sum()),
                           n=int(a.n.sum())))
pm = pd.DataFrame(pm); pm.to_csv(f"{T}/t2_overlap_by_position_per_model.csv", index=False)
print(pm.pivot_table(index=["group", "scheme", "model"], columns="bin", values="excess").round(1).to_string())

# ---------------- item 4: event E on all datasets, per-question rate as the headline
def erates(x):
    c = x[x.samp_n > 0]
    return pd.Series(dict(question=100 * (c.samp_hit > 0).mean(), sample=100 * c.samp_hit.sum() / c.samp_n.sum(),
                          position=100 * c.pos_hit.sum() / c.pos_n.sum(), questions=len(c)))
e = E[E.scheme.isin(E_SCHEMES)]
t4m = e.groupby(["ds", "model", "scheme"]).apply(erates, include_groups=False).groupby(["ds", "model"]).mean().reset_index()
t4m.to_csv(f"{T}/t4_E_by_model.csv", index=False)
t4 = t4m.groupby("ds")[["question", "sample", "position"]].agg(["min", "max"])
t4.columns = [f"{a}_{b}" for a, b in t4.columns]; t4 = t4.reset_index()
allq = e.groupby("ds").apply(erates, include_groups=False)[["question"]].rename(columns={"question": "question_pooled"})
t4 = t4.merge(allq.reset_index(), on="ds"); t4.to_csv(f"{T}/t4_E_summary.csv", index=False)
print("== t4 E (%)"); print(t4.round(1).to_string(index=False))
# separator k among covered replies (per-reply k is what defines the covered positions)
krows = []
for (ds, m), x in e.groupby(["ds", "model"]):
    tot = {}
    for s in x.k_counts:
        for kv in filter(None, str(s).split(";")):
            k, v = kv.split(":"); tot[int(k)] = tot.get(int(k), 0) + int(v)
    n = sum(tot.values()) or 1
    krows.append(dict(ds=ds, model=m, **{f"k={k}": 100 * v / n for k, v in sorted(tot.items())}))
kk = pd.DataFrame(krows).fillna(0)
kk.to_csv(f"{T}/t4_k_covered.csv", index=False); print("== k among covered replies (%)"); print(kk.round(1).to_string(index=False))

# ---------------- item 5: distinct final salt tokens
rows = []
for ds in sorted(e.ds.unique()):
    for flag in ["dist_tok", "dist_char"]:
        for v in [1, 0]:
            x = e[(e.ds == ds) & (e[flag] == v)]
            r = erates(x).to_dict(); r.update(dataset=ds, flag=flag, value=v, share_of_questions=100 * len(x) / len(e[e.ds == ds]))
            rows.append(r)
t5e = pd.DataFrame(rows)[["dataset", "flag", "value", "share_of_questions", "question", "sample", "position", "questions"]]
t5e.to_csv(f"{T}/t5_E_by_distinct.csv", index=False)
print("== t5 E by distinct final tokens (%), pooled over models and DiPmark/SynthID/GumbelSoft")
print(t5e.round(1).to_string(index=False))

def auroc(s, y):
    m = ~(np.isnan(s) | np.isnan(y)); s, y = s[m], y[m]
    if y.sum() in (0, len(y)): return np.nan
    r = pd.Series(s).rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
SC = ["se_discrete", "noncontra", "eigv", "cosine"]; rows = []
for ds in SHORT:
    p = f"{RES}/{ds}/table/scores.parquet"
    if not os.path.exists(p): continue
    d = pd.read_parquet(p); d = d[d.correct.notna()].copy(); d["m"] = d.model.str.split("/").str[-1]
    d["id"] = d.id.astype(str)
    fl = E[(E.ds == ds)][["model", "scheme", "id", "dup", "dist_tok", "dist_char"]].rename(columns={"model": "m"})
    fl["scheme"] = fl.scheme.replace({"None": "none"})
    d = d.merge(fl, on=["m", "scheme", "id", "dup"], how="left")
    for (m, scheme), g in d[d.scheme.isin(["SynthID", "GumbelSoft"])].groupby(["m", "scheme"]):
        for flag in ["dist_tok", "dist_char"]:
            sub = g[g[flag] == 1]; y, ys = g.correct.to_numpy(float), sub.correct.to_numpy(float)
            for sc in SC:
                rows.append(dict(dataset=ds, model=m, scheme=scheme, flag=flag, scorer=sc, n_all=len(g), n_sub=len(sub),
                                 salted_all=auroc(g[f"salted.{sc}"].to_numpy(float), y), salted_sub=auroc(sub[f"salted.{sc}"].to_numpy(float), ys),
                                 fresh_all=auroc(g[f"fresh.{sc}"].to_numpy(float), y), fresh_sub=auroc(sub[f"fresh.{sc}"].to_numpy(float), ys)))
t5a = pd.DataFrame(rows)
t5a["d_salted"] = t5a.salted_sub - t5a.salted_all; t5a["d_fresh"] = t5a.fresh_sub - t5a.fresh_all
t5a["d_salted_minus_fresh"] = t5a.d_salted - t5a.d_fresh
t5a.to_csv(f"{T}/t5_auroc_distinct.csv", index=False)
cols = ["salted_all", "salted_sub", "d_salted", "d_fresh", "d_salted_minus_fresh", "n_sub", "n_all"]
print("== t5 AUROC, distinct-token questions vs all (mean over 4 scorers and 4 datasets)")
print(t5a.groupby(["flag", "scheme"])[cols].mean().round(4).to_string())
print(t5a.groupby(["flag", "model"])[cols].mean().round(4).to_string())
print(t5a.groupby(["flag", "dataset", "scheme"])[cols].mean().round(4).to_string())

# ---------------- 2.6 salt statistics
rows = []
for f in sorted(glob.glob(f"{HERE}/per_file/*.salt.json")):
    name = os.path.basename(f)[:-10]; d, m = name.split("__", 1)
    if d.startswith("gumbelsoft"): continue
    s = json.load(open(f)); kc = s["k_counts"]; tot = sum(kc.values()) or 1
    rows.append(dict(ds=DSN.get(d, d), model=m.split("__")[-1], echo=100 * s["echo_rate"],
                     tokens=f'{s["salt_tokens_median"]} ({s["salt_tokens_min"]}-{s["salt_tokens_max"]})',
                     k1=100 * kc.get("1", 0) / tot, k2=100 * kc.get("2", 0) / tot, k0=100 * kc.get("0", 0) / tot,
                     merge=100 * s["merge_rate"], shared_final=100 * s["shared_final_rate"]))
pd.DataFrame(rows).to_csv(f"{T}/t6_salt.csv", index=False)
print("ANALYZE_DONE")
