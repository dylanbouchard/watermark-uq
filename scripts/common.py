"""Helpers shared by the statistics scripts (bootstrap_ci.py, compute_prr_ci.py)."""
import numpy as np
import pandas as pd

DATASETS = [("triviaqa", "TriviaQA"), ("nq_open", "NQ-Open"), ("popqa", "PopQA"), ("gsm_plus", "GSM-Plus")]


def auroc(y, x):
    """AUROC of confidence x for binary labels y (rank formula, ties averaged), NaN scores dropped."""
    m = ~np.isnan(x)
    y, x = y[m], x[m]
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(x).rank().to_numpy()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def unify_clean_sampling(s):
    """Without a watermark, fixed-key and fresh-key sampling are the same procedure (ordinary
    sampling), but the run drew two independent unwatermarked sample sets. Report one: the
    fixed-key set stands for both, so fresh.* under scheme "none" takes the fixed.* values.
    Salted sampling is a different procedure and keeps its own unwatermarked values."""
    s = s.copy()
    none = s.scheme == "none"
    for c in s.columns:
        if c.startswith("fresh.") and "fixed." + c[len("fresh."):] in s.columns:
            s.loc[none, c] = s.loc[none, "fixed." + c[len("fresh."):]]
    return s
