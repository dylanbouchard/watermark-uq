"""Prediction rejection ratio (PRR) with paired bootstrap intervals, for every AUROC comparison in
Table tab:ci (open-weight models) and Tables tab:api-ds / tab:api-grok-ds (commercial APIs).

    python scripts/compute_prr_ci.py          # B = 2000, seed 20261123

Writes
  results/summary/prr_ci.csv      one row per (model group, dataset, scorer, scheme, comparison, metric)
  results/summary/prr_cells.csv   per-cell PRR changes (point estimates) for the 20 open-weight cells
  results/summary/prr_ci_report.md  implementation check and the six pre-specified checks

Definition (LM-Polygraph, Vashurin et al. 2025; Malinin and Gales 2021)
  Sort responses by score, most confident first. Retaining the k most confident of N gives mean
  quality Q(k) = (sum of correctness of those k) / k. With max rejection fraction a, the curve is
  averaged over the int(a N) points k = N - int(a N) + 1, ..., N (rejection fractions 0, 1/N, ...),
  exactly as lm_polygraph.ue_metrics.PredictionRejectionArea:
      AUC = (1 / int(a N)) * sum_{k > N - int(a N)} Q(k).
  AUC_oracle uses Q(k) = min(k, N1) / k (correct responses kept first), AUC_rnd = N1 / N (the
  expectation of every point under random rejection), and
      PRR = (AUC_unc - AUC_rnd) / (AUC_oracle - AUC_rnd).
  PRR@50 uses a = 0.5, full PRR uses a = 1. PRR is undefined (NaN) when all or none of the rows are
  correct.
  Ties: each tie group of scores contributes the expectation of Q(k) over random orderings within the
  group (exact, because Q(k) is linear in the within-group order for fixed k). This is the PRR
  analogue of the 1/2 tie credit in the AUROC function.

Rows, exclusions, cells and resampling follow scripts/bootstrap_ci.py (open-weight) and
analysis/api_{gpt,grok}/analyze.py (APIs) exactly, including the same seeds and draw order, so every
resample uses the same questions as the published AUROC intervals. A resample enters as a vector of
counts per original row, and PRR on the resample is computed in closed form from those counts.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import common as T  # noqa: E402
from bootstrap_ci import BB, PANEL_A, PANEL_B, SCHEMES, load, wauc  # noqa: E402

ALPHAS = {"prr50": 0.5, "prr": 1.0}
SEED, N_BOOT = 20261123, 2000
SUMMARY = ROOT / "results" / "summary"


def wprr(y, x, W, alphas=(0.5, 1.0)):
    """PRR for each row of the count matrix W (B x n) and each max rejection fraction in `alphas`.
    y in {0, 1}, x = confidence (higher = more confident), NaN scores dropped. Returns {alpha: (B,)}.
    W = ones((1, n)) gives PRR on the original rows."""
    ok = ~np.isnan(x)
    y, x, W = y[ok].astype(float), x[ok], W[:, ok]
    order = np.argsort(-x, kind="mergesort")  # most confident first
    xs, ys, Ws = x[order], y[order], W[:, order]
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])  # tie groups
    m = np.add.reduceat(Ws, starts, axis=1)          # B x G: rows per group
    p = np.add.reduceat(Ws * ys, starts, axis=1)     # B x G: correct rows per group
    Kend = np.cumsum(m, axis=1)
    Kbef = Kend - m
    Cbef = np.cumsum(p, axis=1) - p
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(m > 0, p / m, 0.0)
    N = Kend[:, -1]
    N1 = Cbef[:, -1] + p[:, -1]
    H = np.r_[0.0, np.cumsum(1.0 / np.arange(1, int(N.max()) + 1))]  # harmonic numbers, H[0] = 0
    Ki, Kb = Kend.astype(np.int64), Kbef.astype(np.int64)
    out = {}
    for a in alphas:
        nrej = np.floor(a * N + 1e-9)
        k0 = N - nrej                                 # Q(k) averaged over k in (k0, N]
        L = np.clip(k0[:, None], Kbef, Kend).astype(np.int64)
        dH = H[Ki] - H[L]
        S = (Cbef * dH + r * ((Ki - L) - Kb * dH)).sum(axis=1)
        n1i, k0i, Ni = N1.astype(np.int64), k0.astype(np.int64), N.astype(np.int64)
        orc = np.maximum(0, np.minimum(n1i, Ni) - k0i) + N1 * (H[Ni] - H[np.maximum(n1i, k0i)])
        with np.errstate(invalid="ignore", divide="ignore"):
            unc, orc = S / nrej, orc / nrej
            rnd = N1 / N
            v = (unc - rnd) / (orc - rnd)
        out[a] = np.where((N1 > 0) & (N1 < N) & (nrej > 0), v, np.nan)
    return out


def prr_loop(y, x, a):
    """Reference implementation by brute force (unit weights), for the self-test."""
    ok = ~np.isnan(x)
    y, x = y[ok].astype(float), x[ok]
    n, n1 = len(y), y.sum()
    order = np.argsort(-x, kind="mergesort")
    ys, xs = y[order], x[order]
    e = ys.copy()
    i = 0
    while i < n:  # replace each tie group by its mean (expected order under random tie-breaking)
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        e[i:j + 1] = ys[i:j + 1].mean()
        i = j + 1
    nrej = int(a * n)
    ks = np.arange(n - nrej + 1, n + 1)
    unc = np.mean([e[:k].sum() / k for k in ks])
    orc = np.mean([min(k, n1) / k for k in ks])
    return (unc - n1 / n) / (orc - n1 / n)


def ci(v):
    lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
    return v[0], lo, hi, int(np.isnan(v[1:]).sum())


# ---------------------------------------------------------------------------------------------------
def open_weight(B, seed):
    """Mirror of bootstrap_ci.main with PRR (both alphas) and AUROC point checks."""
    rng = np.random.default_rng(seed)
    cols_a = [(tier, group, label, c) for tier, gs in PANEL_A for group, rows in gs for label, c in rows]
    acc, nowm, aucpt, cells, undefined = {}, {}, {}, [], []
    auc_check = {}  # one full AUROC interval recomputed to confirm identical resamples
    n_cells = 0

    def add(k, v):
        acc[k] = acc.get(k, 0) + v

    for ds, _ in T.DATASETS:
        groups, n = load(ds)
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)
        W = np.vstack([np.ones((1, n)), counts])
        for m in sorted({m for m, _ in groups}):
            n_cells += 1
            G = {sc: g for (mm, sc), g in groups.items() if mm == m}
            lab = {sc: g.correct.notna().to_numpy() for sc, g in G.items()}
            pr, au = {}, {}
            for sc in ["none"] + SCHEMES:
                keep = lab[sc]
                y = G[sc].correct.to_numpy()[keep].astype(int)
                for _, _, _, c in cols_a:
                    x = G[sc][c].to_numpy(float)[keep]
                    pr[(sc, c)] = wprr(y, x, W[:, keep])
                    au[(sc, c)] = wauc(y, x, W[:1, keep])[0]
                    if np.isnan(pr[(sc, c)][0.5][0]):
                        undefined.append((ds, m, sc, c))
            for sc in ("none", "SynthID"):
                kk = lab[sc]
                auc_check[sc] = auc_check.get(sc, 0) + wauc(G[sc].correct.to_numpy()[kk].astype(int),
                                                            G[sc]["fixed.se_discrete"].to_numpy(float)[kk], W[:, kk])
            for tier, group, label, c in cols_a:
                for name, a in ALPHAS.items():
                    nowm[(c, name)] = nowm.get((c, name), 0) + pr[("none", c)][a]
                for sc in SCHEMES:
                    k = ("A", tier, group, label, c, sc, "wm")
                    for name, a in ALPHAS.items():
                        d = pr[(sc, c)][a] - pr[("none", c)][a]
                        add(k + (name,), d)
                        cells.append(dict(dataset=ds, model=m, scorer=c, scheme=sc, contrast="wm", metric=name, delta=d[0]))
                    aucpt[k] = aucpt.get(k, 0) + au[(sc, c)] - au[("none", c)]
            for label, c in BB:
                for sc in SCHEMES:
                    k = ("B", "Panel B", "salted-wm-standard", label, f"salted.{c}", sc, "salted-wm-standard")
                    for name, a in ALPHAS.items():
                        d = pr[(sc, f"salted.{c}")][a] - pr[("none", f"fixed.{c}")][a]
                        add(k + (name,), d)
                        cells.append(dict(dataset=ds, model=m, scorer=f"salted.{c}", scheme=sc,
                                          contrast="salted-wm-standard", metric=name, delta=d[0]))
                    aucpt[k] = aucpt.get(k, 0) + au[(sc, f"salted.{c}")] - au[("none", f"fixed.{c}")]
            for sc in ["none"] + SCHEMES:
                g = G[sc]
                both = g[[f"salted.{c}" for _, c in BB]].notna().all(axis=1).to_numpy() & lab[sc]
                y = g.correct.to_numpy()[both].astype(int)
                for label, c in BB:
                    a_ = {v: wprr(y, g[f"{v}.{c}"].to_numpy(float)[both], W[:, both]) for v in ("salted", "fresh", "fixed")}
                    u_ = {v: wauc(y, g[f"{v}.{c}"].to_numpy(float)[both], W[:1, both])[0] for v in ("salted", "fresh", "fixed")}
                    for contrast, other, schemes in PANEL_B:
                        if sc in schemes:
                            k = ("B", "Panel B", contrast, label, f"salted.{c}", sc, contrast)
                            for name, a in ALPHAS.items():
                                d = a_["salted"][a] - a_[other][a]
                                add(k + (name,), d)
                                cells.append(dict(dataset=ds, model=m, scorer=f"salted.{c}", scheme=sc,
                                                  contrast=contrast, metric=name, delta=d[0]))
                                if contrast == "salted-standard":
                                    nowm[(f"paired.fixed.{c}", name)] = nowm.get((f"paired.fixed.{c}", name), 0) + a_["fixed"][a]
                            aucpt[k] = aucpt.get(k, 0) + u_["salted"] - u_[other]
        print(f"{ds}: done ({n_cells} cells so far)", flush=True)
    assert n_cells == 20, n_cells

    ref = pd.read_csv(SUMMARY / "bootstrap_ci.csv")
    refd = {(r.scorer, r.scheme, r.contrast): r for r in ref.itertuples()}
    # identical resamples: AUROC interval of fixed-key SE under SynthID must match bootstrap_ci.csv
    v = (auc_check["SynthID"] - auc_check["none"]) / n_cells
    r0 = refd[("fixed.se_discrete", "SynthID", "wm")]
    lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
    assert abs(v[0] - r0.mean) < 1e-12, (v[0], r0)
    if (B, seed) == (N_BOOT, SEED):
        assert abs(lo - r0.lo) < 1e-12 and abs(hi - r0.hi) < 1e-12, (lo, hi, r0)

    rows = []
    for (panel, tier, group, label, c, sc, contrast, name), v in acc.items():
        v = v / n_cells
        mean, lo, hi, nund = ci(v)
        r = refd[(c, sc, contrast)]
        apt = aucpt[(panel, tier, group, label, c, sc, contrast)] / n_cells
        assert abs(apt - r.mean) < 1e-9, (c, sc, contrast, apt, r.mean)  # same rows as Table 7
        if contrast == "wm":
            pnw = nowm[(c, name)][0] / n_cells
        elif contrast == "salted-wm-standard":
            pnw = nowm[(f"fixed.{c.split('.', 1)[1]}", name)][0] / n_cells
        elif contrast == "salted-standard":
            pnw = nowm[(f"paired.fixed.{c.split('.', 1)[1]}", name)][0] / n_cells
        else:
            pnw = np.nan
        rows.append(dict(model_group="open-weight", dataset="mean of 20 cells", panel=panel, tier=tier, group=group,
                         label=label, scorer=c, scheme=sc, comparison=contrast, metric=name, mean=mean, lo=lo, hi=hi,
                         n_cells=n_cells, prr_nowm=pnw, auroc_mean=r.mean, auroc_lo=r.lo, auroc_hi=r.hi,
                         undefined_resamples=nund))
    return pd.DataFrame(rows), pd.DataFrame(cells), undefined


# ---------------------------------------------------------------------------------------------------
API_DATASETS = [d for d, _ in T.DATASETS]
API_SC = [("Semantic entropy", "se_discrete"), ("Non-contradiction", "noncontra"), ("EigV", "eigv"),
          ("Cosine similarity", "cosine")]
API = {
    "GPT-6-luna": dict(runs={"nowm": "openai__gpt-6-luna-nowm", "wm": "openai__gpt-6-luna-wm"},
                       arms={"nowm_clean": ("nowm", "fixed"), "wm_clean": ("wm", "fixed"),
                             "nowm_salted": ("nowm", "salted"), "wm_salted": ("wm", "salted")},
                       diffs={"WM effect (clean)": ("wm_clean", "nowm_clean"),
                              "WM effect (salted)": ("wm_salted", "nowm_salted"),
                              # not in tab:api-ds, reported for reference only
                              "WM salted - noWM clean (supplementary)": ("wm_salted", "nowm_clean")},
                       ref=ROOT / "analysis" / "api_gpt" / "bootstrap_wm_effects.csv"),
    "Grok-4.20": dict(runs={"nowm": "xai__grok-4.20-nr-nowm", "wm": "xai__grok-4.20-nr-wm"},
                      arms={"nowm_clean": ("nowm", "fixed"), "wm_clean": ("wm", "fixed"), "wm_salted": ("wm", "salted")},
                      diffs={"WM clean - noWM clean": ("wm_clean", "nowm_clean"),
                             "WM salted - noWM clean": ("wm_salted", "nowm_clean")},
                      ref=ROOT / "analysis" / "api_grok" / "bootstrap.csv"),
}


def api(name, spec, B, seed):
    """Mirror of the bootstrap in analysis/api_{gpt,grok}/analyze.py with PRR. Index resamples are turned
    into count vectors (identical PRR, since duplicated rows share a score and a label)."""
    rng = np.random.default_rng(seed)
    per, arm_vals, undefined, aucpt = {}, {}, [], {}
    for ds in API_DATASETS:
        SC = {r: pd.read_csv(ROOT / "results" / ds / "uq" / f"{f}.scores.csv.gz").set_index(["id", "dup"])
              for r, f in spec["runs"].items()}
        keys = sorted(set(SC["nowm"].index) & set(SC["wm"].index))
        n = len(keys)
        idxs = rng.integers(0, n, size=(B, n))  # same draw as analyze.py
        W = np.zeros((B, n))
        np.add.at(W, (np.repeat(np.arange(B), n), idxs.ravel()), 1.0)
        W = np.vstack([np.ones((1, n)), W])
        for arm, (run, var) in spec["arms"].items():
            s = SC[run].loc[keys]
            y = s["correct"].to_numpy(float)
            ok = ~np.isnan(y)
            for _, c in API_SC:
                x = s[f"{var}.{c}"].to_numpy(float)
                arm_vals[(ds, arm, c)] = wprr(y[ok].astype(int), x[ok], W[:, ok])
                aucpt[(ds, arm, c)] = wauc(y[ok].astype(int), x[ok], W[:, ok])
                if np.isnan(arm_vals[(ds, arm, c)][0.5][0]):
                    undefined.append((name, ds, arm, c))
    ref = pd.read_csv(spec["ref"])
    refd = {(r.dataset, r.scorer, r.difference): r for r in ref.itertuples()}
    rows = []
    for label, c in API_SC:
        for d, (x1, x0) in spec["diffs"].items():
            au = np.vstack([aucpt[(ds, x1, c)] - aucpt[(ds, x0, c)] for ds in API_DATASETS])
            for metric, a in ALPHAS.items():
                v = np.vstack([arm_vals[(ds, x1, c)][a] - arm_vals[(ds, x0, c)][a] for ds in API_DATASETS])
                for k, ds in enumerate(API_DATASETS + ["average"]):
                    vv = v.mean(0) if ds == "average" else v[k]
                    uu = au.mean(0) if ds == "average" else au[k]
                    mean, lo, hi, nund = ci(vv)
                    amean, alo, ahi, _ = ci(uu)
                    if (ds, c, d) in refd:  # same rows and resamples as the published AUROC intervals
                        r = refd[(ds, c, d)]
                        assert abs(amean - r.point) < 1e-9, (name, ds, c, d)
                        if (B, seed) == (N_BOOT, SEED):
                            assert abs(alo - r._5) < 1e-9 and abs(ahi - r._6) < 1e-9, (name, ds, c, d, alo, r._5)
                    base = (np.mean([arm_vals[(q, x0, c)][a][0] for q in API_DATASETS]) if ds == "average"
                            else arm_vals[(ds, x0, c)][a][0])
                    rows.append(dict(model_group=name, dataset=ds, panel="API", tier="", group="", label=label,
                                     scorer=c, scheme="provider watermark", comparison=d, metric=metric, mean=mean,
                                     lo=lo, hi=hi, n_cells=4 if ds == "average" else 1, prr_nowm=base if "nowm" in x0 else np.nan,
                                     auroc_mean=amean, auroc_lo=alo, auroc_hi=ahi, undefined_resamples=nund))
    arms = pd.DataFrame([dict(model_group=name, dataset=ds, arm=arm, scorer=c, prr50=v[0.5][0], prr=v[1.0][0])
                         for (ds, arm, c), v in arm_vals.items()])
    return pd.DataFrame(rows), arms, undefined


# ---------------------------------------------------------------------------------------------------
def implementation_check(lines):
    """(1) closed form == brute force on random data with ties and weights; (2) agreement with
    lm-polygraph's PredictionRejectionArea on one real cell (if its source is available)."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        n = rng.integers(5, 60)
        y = rng.integers(0, 2, n)
        x = rng.integers(0, 8, n).astype(float)
        x[rng.random(n) < 0.1] = np.nan
        w = rng.integers(0, 3, n)
        # weighted closed form vs brute force on the explicitly duplicated rows
        yy, xx = np.repeat(y, w), np.repeat(x, w)
        if np.nansum(w) == 0 or len(np.unique(yy[~np.isnan(xx)])) < 2:
            continue
        got = wprr(y, x, w[None, :].astype(float))
        for a in (0.5, 1.0):
            worst = max(worst, abs(got[a][0] - prr_loop(yy, xx, a)))
    lines.append(f"- Closed-form weighted PRR vs brute-force loop on duplicated rows (200 random tied/weighted "
                 f"cases, both alphas): max |difference| = {worst:.2e}.")
    assert worst < 1e-10
    return worst


def polygraph_check(lines, src):
    import importlib.util
    import types
    pkg = types.ModuleType("lmpg")
    pkg.__path__ = [str(src)]
    sys.modules["lmpg"] = pkg
    mods = {}
    for mod in ("ue_metric", "pred_rej_area"):
        spec = importlib.util.spec_from_file_location(f"lmpg.{mod}", src / f"{mod}.py")
        mods[mod] = importlib.util.module_from_spec(spec)
        sys.modules[f"lmpg.{mod}"] = mods[mod]
        spec.loader.exec_module(mods[mod])
    um, pra = mods["ue_metric"], mods["pred_rej_area"]

    def lmpg(y, x, a):
        f = pra.PredictionRejectionArea(max_rejection=a)
        ue = -x  # lm-polygraph: higher = more uncertain
        return um.normalize_metric(f(ue, y), f(-y.astype(float), y), um.get_random_scores(f, y))

    groups, _ = load("triviaqa")
    g = groups[("Qwen/Qwen3-8B", "SynthID")]
    g = g[g.correct.notna()]
    y = g.correct.to_numpy().astype(int)
    out = []
    for c in ("lnsp_q", "fixed.se_discrete"):
        x = g[c].to_numpy(float)
        ok = ~np.isnan(x)
        yo, xo = y[ok], x[ok]
        n_tied = len(xo) - len(np.unique(xo))
        for a in (0.5, 1.0):
            ours = wprr(yo, xo, np.ones((1, len(yo))))[a][0]
            ref = lmpg(yo, xo, a)
            # lm-polygraph breaks ties by argsort order; average it over random tie orderings too
            prm = np.random.default_rng(1)
            reps = []
            for _ in range(100):
                pi = prm.permutation(len(yo))
                reps.append(lmpg(yo[pi], xo[pi], a))
            out.append((c, a, n_tied, ours, ref, float(np.mean(reps))))
    lines.append("- lm-polygraph 0.7.0 `PredictionRejectionArea` + `normalize_metric` (oracle = `f(-target, target)`, "
                 "random = `get_random_scores`, 1,000 shuffles), TriviaQA, Qwen3-8B, SynthID, graded rows:")
    lines.append("")
    lines.append("  | Scorer | max rejection | tied rows | ours | lm-polygraph | lm-polygraph, mean over 100 row orders |")
    lines.append("  |---|---|---:|---:|---:|---:|")
    for c, a, nt, o, r, rm in out:
        lines.append(f"  | {c} | {a} | {nt} | {o:.5f} | {r:.5f} | {rm:.5f} |")
    lines.append("")
    return out


# ---------------------------------------------------------------------------------------------------
def checks(ow, apis, lines):
    P = ow[ow.metric == "prr50"].set_index(["scorer", "scheme", "comparison"])
    f3 = lambda v: f"{v:+.3f}"  # noqa: E731
    fci = lambda r: f"{f3(r['mean'])} [{f3(r['lo'])}, {f3(r['hi'])}]"  # noqa: E731
    res = {}

    # 1. Sign agreement
    lines.append("### Check 1. Sign agreement (Table 7 panels A and B, |mean ΔAUROC| ≥ 0.01)")
    lines.append("")
    sub = P[P.auroc_mean.abs() >= 0.01]
    dis = sub[np.sign(sub["mean"]) != np.sign(sub.auroc_mean)]
    res[1] = len(dis) == 0
    lines.append(f"**{'PASS' if res[1] else 'FAIL'}**: {len(sub)} scorer-scheme-comparison entries qualify, "
                 f"{len(sub) - len(dis)} agree in sign, {len(dis)} disagree.")
    for (c, sc, cmp), r in dis.iterrows():
        lines.append(f"- Disagreement: {r.label} ({c}), {sc}, {cmp}: ΔAUROC {f3(r.auroc_mean)}, ΔPRR@50 {fci(r)}")
    lines.append("")

    # 2. Access levels
    lines.append("### Check 2. Access levels (SynthID and GumbelSoft)")
    lines.append("")
    api_cols = [f"{c}_q" for c in ("sp", "lnsp", "mtp", "negent_mean")] + [f"fixed.{c}" for _, c in BB]
    full_cols = [f"{c}_p" for c in ("sp", "lnsp", "mtp", "negent_mean")] + [f"fresh.{c}" for _, c in BB]
    apis_ = [(c, sc, P.loc[(c, sc, "wm")]) for sc in ("SynthID", "GumbelSoft") for c in api_cols]
    full_ = [(c, sc, P.loc[(c, sc, "wm")]) for sc in ("SynthID", "GumbelSoft") for c in full_cols]
    a_ok = all(r["mean"] < 0 and r["hi"] < 0 for _, _, r in apis_)
    min_dec = min(abs(r["mean"]) for _, _, r in apis_)
    max_full = max(abs(r["mean"]) for _, _, r in full_)
    b_ok = max_full < min_dec
    res[2] = a_ok and b_ok
    lines.append(f"**{'PASS' if res[2] else 'FAIL'}**. (a) Every API-access scorer (single generation from q, "
                 f"fixed-key consistency) below zero with interval excluding zero: {'yes' if a_ok else 'no'}. "
                 f"(b) Largest |Δ| among full-access scorers (single generation from p, fresh-key consistency) "
                 f"= {max_full:.3f}, smallest API-access decrease = {min_dec:.3f} (pooled over both schemes): "
                 f"{'yes' if b_ok else 'no'}.")
    lines.append("")
    lines.append("| Scorer | SynthID | GumbelSoft |")
    lines.append("|---|---:|---:|")
    for c in api_cols + full_cols:
        lines.append(f"| {c} | {fci(P.loc[(c, 'SynthID', 'wm')])} | {fci(P.loc[(c, 'GumbelSoft', 'wm')])} |")
    lines.append("")

    # 3. Echoed salts vs fixed key
    lines.append("### Check 3. Salted minus fixed key, SynthID and GumbelSoft")
    lines.append("")
    r3 = [(lab, sc, P.loc[(f"salted.{c}", sc, "salted-fixed")]) for lab, c in BB for sc in ("SynthID", "GumbelSoft")]
    res[3] = all(r["mean"] > 0 and r["lo"] > 0 for _, _, r in r3)
    lines.append(f"**{'PASS' if res[3] else 'FAIL'}**: " + ". ".join(f"{lab} {sc} {fci(r)}" for lab, sc, r in r3) + ".")
    lines.append("")

    # 4. Echoed salts vs fresh keys
    lines.append("### Check 4. Salted minus fresh keys (report only, no pass/fail criterion was specified)")
    lines.append("")
    r4 = [(lab, sc, P.loc[(f"salted.{c}", sc, "salted-fresh")]) for lab, c in BB for sc in SCHEMES]
    ms = [r["mean"] for _, _, r in r4]
    excl = [(lab, sc, r) for lab, sc, r in r4 if r["lo"] > 0 or r["hi"] < 0]
    lines.append(f"Range {min(ms):+.3f} to {max(ms):+.3f} over 4 scorers x 4 schemes. "
                 f"{16 - len(excl)} of 16 intervals contain zero.")
    for lab, sc, r in excl:
        lines.append(f"- Excludes zero: {lab}, {sc}: {fci(r)}")
    lines.append("")
    lines.append("| Scorer | " + " | ".join(SCHEMES) + " |")
    lines.append("|---|" + "---:|" * 4)
    for lab, c in BB:
        lines.append(f"| {lab} | " + " | ".join(fci(P.loc[(f'salted.{c}', sc, 'salted-fresh')]) for sc in SCHEMES) + " |")
    lines.append("")

    # 5. Echoed salts vs no watermark
    lines.append("### Check 5. Echoed salts with watermark minus standard sampling without a watermark (report only)")
    lines.append("")
    r5 = [(lab, sc, P.loc[(f"salted.{c}", sc, "salted-wm-standard")]) for lab, c in BB for sc in SCHEMES]
    worst = min(r5, key=lambda t: t[2]["mean"])
    excl = [(lab, sc, r) for lab, sc, r in r5 if r["lo"] > 0 or r["hi"] < 0]
    lines.append(f"Largest decrease: {worst[0]}, {worst[1]}: {fci(worst[2])}. "
                 f"{16 - len(excl)} of 16 intervals contain zero.")
    for lab, sc, r in excl:
        lines.append(f"- Excludes zero: {lab}, {sc}: {fci(r)}")
    lines.append("")
    lines.append("| Scorer | " + " | ".join(SCHEMES) + " |")
    lines.append("|---|" + "---:|" * 4)
    for lab, c in BB:
        lines.append(f"| {lab} | " + " | ".join(fci(P.loc[(f'salted.{c}', sc, 'salted-wm-standard')]) for sc in SCHEMES) + " |")
    lines.append("")

    # 6. Commercial APIs
    lines.append("### Check 6. Commercial APIs, average over the four datasets")
    lines.append("")
    A = apis[(apis.metric == "prr50") & (apis.dataset == "average")].set_index(["model_group", "scorer", "comparison"])
    spec6 = {"GPT-6-luna": ("WM effect (clean)", "WM effect (salted)", 0.006),
             "Grok-4.20": ("WM clean - noWM clean", "WM salted - noWM clean", 0.004)}
    ok6 = True
    lines.append("Margins are the paper's AUROC statements: GPT-6-luna \"salted scorers were within 0.006 of salted "
                 "scorers without it\" (WM salted − no-WM salted, the salted comparison of tab:api-ds), Grok-4.20 "
                 "\"no scorer falling more than 0.004 below its no-watermark AUROC\" (WM salted − no-WM standard, "
                 "tab:api-grok-ds).")
    lines.append("")
    lines.append("| Model | Scorer | Standard: WM − no WM, ΔPRR@50 | ΔAUROC | Echoed salts, ΔPRR@50 | ΔAUROC | within margin |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for mg, (std, sal, margin) in spec6.items():
        for lab, c in API_SC:
            s, e = A.loc[(mg, c, std)], A.loc[(mg, c, sal)]
            ok_s, ok_e = s["mean"] < 0, e["mean"] >= -margin
            ok6 &= ok_s and ok_e
            lines.append(f"| {mg} | {lab} | {fci(s)} | {f3(s.auroc_mean)} | {fci(e)} | {f3(e.auroc_mean)} | "
                         f"{'yes' if ok_e else 'no'} (≥ −{margin}) |")
    res[6] = ok6
    lines.append("")
    lines.append(f"**{'PASS' if ok6 else 'FAIL'}** (standard sampling lowers PRR@50 for every scorer on both APIs, and "
                 f"with echoed salts no scorer is more than the margin below).")
    sup = A.xs("WM salted - noWM clean (supplementary)", level="comparison").loc["GPT-6-luna"]
    lines.append("")
    lines.append("Supplementary, GPT-6-luna WM salted − no-WM standard (not a tab:api-ds column): "
                 + ". ".join(f"{dict(API_SC_INV)[c]} {fci(r)}" for c, r in sup.iterrows()) + ".")
    lines.append("")
    return res


API_SC_INV = [(c, lab) for lab, c in API_SC]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--polygraph-src", default=None,
                    help="directory holding lm_polygraph/ue_metrics/{ue_metric,pred_rej_area}.py for the cross-check")
    args = ap.parse_args()

    L = ["# PRR@50 and full PRR with paired bootstrap intervals", "",
         "Generated by `scripts/compute_prr_ci.py`. No new responses or samples. Rows, exclusions, cells, seeds and "
         "resampled questions are those of the AUROC intervals (Table tab:ci, tab:api-ds, tab:api-grok-ds). "
         "The script asserts that its AUROC point estimates reproduce every published one and that the "
         "resampled questions reproduce published AUROC intervals exactly.", "",
         "## Implementation check", ""]
    implementation_check(L)
    if args.polygraph_src:
        polygraph_check(L, Path(args.polygraph_src))
    L += ["Formula: PRR = (AUC_unc − AUC_rnd) / (AUC_oracle − AUC_rnd), with AUC the mean over k = N − ⌊aN⌋ + 1, …, N "
          "of the mean correctness of the k most confident responses (a = 0.5 for PRR@50, 1 for full PRR), "
          "AUC_oracle from min(k, N1)/k and AUC_rnd = N1/N. Ties in score take the expected value over random "
          "orderings within the tie group.", ""]

    ow, cells, und_ow = open_weight(args.B, args.seed)
    api_rows, api_arms, und_api = [], [], []
    for name, spec in API.items():
        r, a, u = api(name, spec, args.B, args.seed)
        api_rows.append(r)
        api_arms.append(a)
        und_api += u
        print(f"{name}: done", flush=True)
    apis = pd.concat(api_rows, ignore_index=True)
    out = pd.concat([ow, apis], ignore_index=True)
    out.to_csv(SUMMARY / "prr_ci.csv", index=False)
    cells.to_csv(SUMMARY / "prr_cells.csv", index=False)
    pd.concat(api_arms).to_csv(SUMMARY / "prr_api_arms.csv", index=False)

    L += ["## Undefined PRR", ""]
    nund = int(out.undefined_resamples.sum())
    L.append(f"- Point estimates: {len(und_ow)} open-weight (cell, scheme, scorer) and {len(und_api)} API "
             f"(dataset, arm, scorer) PRR values are undefined (no correct or no incorrect responses).")
    for u in und_ow + und_api:
        L.append(f"  - {u}")
    L.append(f"- Bootstrap: {nund} undefined replicate means in total across all rows "
             "(dropped by the percentile, as in the AUROC script).")
    L.append("")
    L += ["## Pre-specified checks (PRR@50)", ""]
    res = checks(ow, apis, L)
    L.insert(4, "Summary: " + ", ".join(f"check {k} {'PASS' if v else 'FAIL'}" for k, v in res.items())
             + ", checks 4 and 5 are report-only.\n")
    (SUMMARY / "prr_ci_report.md").write_text("\n".join(L) + "\n")
    print(f"wrote {SUMMARY / 'prr_ci.csv'} ({len(out)} rows), prr_cells.csv, prr_api_arms.csv, prr_ci_report.md")


if __name__ == "__main__":
    main()
