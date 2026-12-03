"""Paired bootstrap intervals for the mean change in AUROC over the 20 dataset-model cells.

    python scripts/bootstrap_ci.py            # B = 2000, seed 20261123

Writes results/summary/bootstrap_ci.csv with one row per (scorer, scheme, contrast): the point
estimate on the original data (`mean`, not the bootstrap mean) and the percentile 95% interval
(`lo`, `hi`).

Design
  * Unit of resampling is the question (a row position: TriviaQA has 971 ids, 29 of them twice, and
    each row is one question). Per dataset, one B x 1000 matrix of resample counts is drawn and shared
    by all five models, every scheme and every sampling condition, so intervals carry the correlation
    across models and conditions.
  * In each replicate, AUROC is computed for every (dataset, model, scheme, scorer), each per-cell
    difference is formed, and the differences are averaged over the 20 cells with equal weight.
  * AUROC on a resample equals the Mann-Whitney statistic of the original rows weighted by their
    resample counts, so each column is sorted once and all B replicates are computed as matrix sums.
    With unit weights this is common.auroc exactly.
  * Exclusions are those of the paper tables: NaN scores drop out of that scorer's AUROC (e.g.
    undefined P(True) or verbalized confidence), fresh keys without a watermark take the shared
    unwatermarked (fixed-key) sample set (common.unify_clean_sampling), and paired contrasts
    between sampling conditions use only originals with all four salted scores defined.

Contrasts
  Panel A, contrast "wm":  AUROC under the scheme minus AUROC of the same column without a watermark.
  Panel B, on the paired rows of each cell:
    "salted-fresh"  salted minus fresh keys, per scheme
    "salted-fixed"  salted minus fixed key, per scheme
    "salted-standard"  salted minus standard sampling, no watermark (scheme "none")
  Panel B, each condition on its own original responses (rows as in panel A):
    "salted-wm-standard"  salted under the scheme minus standard sampling without a watermark
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common as T

ROOT = Path(__file__).resolve().parents[1]
SCHEMES = ["KGW", "DiPmark", "SynthID", "GumbelSoft"]
BB = [("Semantic entropy", "se_discrete"), ("Non-contradiction", "noncontra"), ("EigV", "eigv"),
      ("Cosine similarity", "cosine")]
SINGLE = [("SP", "sp"), ("LNSP", "lnsp"), ("MTP", "mtp"), ("Mean negentropy", "negent_mean")]
PTRUE = r"$P(\mathrm{True})$"

# (tier, [(group, [(label, column)])]); group headings and names follow Table 1 (auroc_main.tex).
PANEL_A = [
    ("Full access (key and unwatermarked probabilities $p$)", [
        ("Single generation, unwatermarked $p$", [(l, f"{c}_p") for l, c in SINGLE]),
        ("Watermark-aware", [("Centred SP", "sp_centred"), ("Centred LNSP", "lnsp_centred"),
                             ("Centred MTP", "mtp_centred")]),
        ("Sampling, fresh keys", [(l, f"fresh.{c}") for l, c in BB] + [("MC sequence entropy", "fresh.mcse_p")]),
        ("Reflexive, unwatermarked $p$", [(PTRUE, "ptrue_norm_p")]),
    ]),
    ("API access (text and watermarked probabilities $q$)", [
        ("Single generation, watermarked $q$", [(l, f"{c}_q") for l, c in SINGLE]),
        ("Sampling, fixed key", [(l, f"fixed.{c}") for l, c in BB] + [("MC sequence entropy", "fixed.mcse_q")]),
        ("Sampling, echoed salts", [(l, f"salted.{c}") for l, c in BB]),
        ("Reflexive, watermarked $q$", [(PTRUE, "ptrue_norm_q"), ("Verbalized confidence", "verb_2s")]),
    ]),
]
PANEL_B = [("salted-fresh", "fresh", SCHEMES), ("salted-fixed", "fixed", SCHEMES),
           ("salted-standard", "fixed", ["none"])]


def wauc(y, x, W):
    """AUROC (P(score of a correct row > score of an incorrect row), ties 1/2) for each row of the
    weight matrix W (B x n), NaN scores dropped. W = ones((1, n)) gives common.auroc."""
    ok = ~np.isnan(x)
    y, x, W = y[ok], x[ok], W[:, ok]
    order = np.argsort(x, kind="mergesort")
    xs, ys, Ws = x[order], y[order], W[:, order]
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])  # tie groups
    gp = np.add.reduceat(Ws * ys, starts, axis=1)
    gn = np.add.reduceat(Ws * (1 - ys), starts, axis=1)
    below = np.cumsum(gn, axis=1) - gn
    num = (gp * (below + 0.5 * gn)).sum(axis=1)
    den = gp.sum(axis=1) * gn.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def load(ds):
    """{(model, scheme): DataFrame} with rows in the same (id, dup) order for every model and scheme."""
    s = T.unify_clean_sampling(pd.read_parquet(ROOT / "results" / ds / "table" / "scores.parquet"))
    shown = [m for m, g in s.groupby("model") if g.correct.notna().mean() >= 0.9]
    s = s[s.model.isin(shown)].sort_values(["model", "scheme", "id", "dup"])
    groups = {k: g.reset_index(drop=True) for k, g in s.groupby(["model", "scheme"])}
    ref = next(iter(groups.values()))[["id", "dup"]]
    assert all(g[["id", "dup"]].equals(ref) for g in groups.values()), ds
    return groups, len(ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--out", default=str(ROOT / "results" / "summary" / "bootstrap_ci.csv"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    cols_a = [(tier, group, label, c) for tier, gs in PANEL_A for group, rows in gs for label, c in rows]
    # sums over cells of the per-cell differences: [0] point estimate, [1:] replicates
    acc = {}
    n_cells = 0
    for ds, _ in T.DATASETS:
        groups, n = load(ds)
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=args.B).astype(float)  # B x n
        W = np.vstack([np.ones((1, n)), counts])
        models = sorted({m for m, _ in groups})
        for m in models:
            n_cells += 1
            # A rows with an undefined label would be excluded here as in the paper tables
            # (none exist: every row is graded).
            G = {sc: g for (mm, sc), g in groups.items() if mm == m}
            lab = {sc: g.correct.notna().to_numpy() for sc, g in G.items()}
            au = {}
            for sc in ["none"] + SCHEMES:
                keep = lab[sc]
                y = G[sc].correct.to_numpy()[keep].astype(int)
                for _, _, _, c in cols_a:
                    au[(sc, c)] = wauc(y, G[sc][c].to_numpy(float)[keep], W[:, keep])
            for tier, group, label, c in cols_a:
                for sc in SCHEMES:
                    k = (tier, group, label, c, sc, "wm")
                    acc[k] = acc.get(k, 0) + (au[(sc, c)] - au[("none", c)])
            # Echoed salts under the scheme minus standard (fixed-key) sampling without a watermark, each
            # on its own original responses (rows and exclusions as in panel A, so not paired rows).
            for label, c in BB:
                for sc in SCHEMES:
                    k = ("Panel B", "salted-wm-standard", label, f"salted.{c}", sc, "salted-wm-standard")
                    acc[k] = acc.get(k, 0) + (au[(sc, f"salted.{c}")] - au[("none", f"fixed.{c}")])
            for sc in ["none"] + SCHEMES:
                g = G[sc]
                both = g[[f"salted.{c}" for _, c in BB]].notna().all(axis=1).to_numpy() & lab[sc]
                y = g.correct.to_numpy()[both].astype(int)
                for label, c in BB:
                    a = {v: wauc(y, g[f"{v}.{c}"].to_numpy(float)[both], W[:, both]) for v in ("salted", "fresh", "fixed")}
                    for contrast, other, schemes in PANEL_B:
                        if sc in schemes:
                            k = ("Panel B", contrast, label, f"salted.{c}", sc, contrast)
                            acc[k] = acc.get(k, 0) + (a["salted"] - a[other])
        print(f"{ds}: done ({n_cells} cells so far)", flush=True)
    assert n_cells == 20, n_cells

    out = []
    for (tier, group, label, c, sc, contrast), v in acc.items():
        v = v / n_cells
        if np.isnan(v[1:]).any():
            print("WARNING: undefined replicate for", label, c, sc, contrast)
        lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
        out.append(dict(panel="B" if tier == "Panel B" else "A", tier=tier, group=group, label=label,
                        scorer=c, scheme=sc, contrast=contrast, mean=v[0], lo=lo, hi=hi,
                        boot_mean=np.nanmean(v[1:])))
    df = pd.DataFrame(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(df)} rows, B={args.B}, seed={args.seed})")


if __name__ == "__main__":
    main()
