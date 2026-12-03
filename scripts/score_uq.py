"""UQ scores of every original response, and their AUROC under each watermark scheme where graded.

    PYTHONPATH=src python scripts/score_uq.py --dataset nq_open            # every model in results/nq_open

Inputs, per model: the answer pass (<model>.jsonl.gz), the teacher-forced pass (<model>.tf.jsonl.gz,
--tf only) and the Gemini grades (grades/<model>.gemini.jsonl, optional). Every original response
is scored; "correct" is empty where it is not graded yet, and AUROC uses the graded rows.
Every score is a confidence (higher = more likely correct). Views: "p" is the clean sampling
distribution (Step.logp_clean: the model after temperature and top-k, renormalised over the
top_k candidates), "q" is what the token was drawn from (Step.logp_wm); under no watermark q = p.

Single generation, from the answer pass (each for view p and q):
  sp, lnsp, mtp            sequence prob., length-normalised (same ranking as perplexity), min token prob.
  margin                   mean over tokens of top-1 minus top-2 probability
  negent_mean, negent_min  mean and min top-k token negentropy (over the 50 stored candidates)
Single generation, from the teacher-forced pass (p only; models with a .tf file):
  ent_mean, ent_max        negated mean and max full-vocabulary token entropy
  renyi, fisher_rao        LM-Polygraph RenyiNeg and FisherRao, as confidences (mean of renyi_t2, fisher_rao_t2)
  pmi                      mean of log p(y_t | x, y<t) - log p(y_t | y<t) (chat-turn unconditional)
Watermark-specific (watermarking.scorers):
  cs_min, cs_avg, sp_centred, lnsp_centred, mtp_centred, lev_mean, lev_min (clean token probs), dec
Sampling, for each sample set V in {fixed, fresh, salted} (5 samples plus the original):
  V.em                     share of samples equal to the original after normalisation
  V.nsets                  minus the number of semantic sets (bidirectional entailment, all 6 answers)
  V.se_discrete            minus discrete semantic entropy over the 6 answers
  V.se_p, V.se_q           minus white-box semantic entropy (cluster mass from length-normalised probs;
                           not for salted, whose token ids include the echoed salt)
  V.mcse_p, V.mcse_q       minus Monte Carlo sequence entropy (mean -log prob of the 5 samples)
  V.noncontra, V.entail    mean bidirectional (1 - P(contradiction)) / P(entailment), original vs samples
  V.lexsim                 mean ROUGE-L F1, original vs samples
  V.cosine                 mean cosine similarity (all-MiniLM-L6-v2), original vs samples
  V.bertscore              mean BERTScore F1 (roberta-large, layer 17, no idf/rescaling)
  V.deg, V.eigv, V.ecc     LM-Polygraph Deg, EigV, Ecc on the symmetric entailment matrix of the 6

Outputs in results/<dataset>/uq/: <model>.scores.csv.gz (one row per graded original), auroc.csv
(AUROC per model, scheme and scorer; delta to no watermark with a paired bootstrap CI over
questions; AUROC on the questions whose label did not change), and cache/ (NLI and similarity
results, so a rerun only computes new pairs).
"""
import argparse
import collections
import gzip
import json
import math
import pickle
import re
import string
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermarking import scorers  # noqa: E402
from watermarking.vllm_backend import load_row, make_scheme  # noqa: E402

VARIANTS = ("fixed", "fresh", "salted")
SCHEMES = (None, "KGW", "DiPmark", "Gumbel", "GumbelSoft", "SynthID")


def norm(text):
    text = text.lower().strip().translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def same(a, b):
    """Answers equal after normalisation: NLI is skipped and they count as entailing each other
    (entailment 1, neutral and contradiction 0)."""
    return a == b or norm(a) == norm(b)


# --- loading -------------------------------------------------------------------------------------


def load_answers(path, keep=None):
    """{(scheme, id, dup): {"orig": row, "fixed"/"fresh"/"salted": [rows]}} for every original
    (or only the keys in `keep`). dup numbers repeated occurrences of an id (as in grade_gemini.py)."""
    seen, groups = collections.Counter(), collections.defaultdict(lambda: {v: [] for v in VARIANTS})
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            c = (r["scheme"], r["variant"], r["sample"], r["id"])
            dup = seen[c]
            seen[c] += 1
            k = (r["scheme"], r["id"], dup)
            if keep is not None and k not in keep:
                continue
            if r["variant"] == "fixed" and r["sample"] == 0:
                groups[k]["orig"] = r
            else:
                if r["variant"] == "salted":
                    if r.get("answer_text") is None:
                        continue  # salt not echoed: not decorrelated, dropped
                    r["text"] = r["answer_text"]
                groups[k][r["variant"]].append(r)
    return groups


def load_tf(path):
    if not path.exists():
        return {}
    seen, out = collections.Counter(), {}
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["variant"] != "fixed" or r["sample"] != 0:
                continue
            c = (r["scheme"], r["id"])
            out[(r["scheme"], r["id"], seen[c])] = r
            seen[c] += 1
    return out


# --- single generation ---------------------------------------------------------------------------


def view_logps(step, view):
    lp = step.logp_clean if view == "p" else step.logp_wm
    return np.asarray(lp, dtype=np.float64)


def single_scores(gen, scheme_name, key):
    out = {}
    if not gen.steps:
        return out
    for v in ("p", "q"):
        chosen = np.array([view_logps(s, v)[s.chosen] for s in gen.steps])
        chosen = np.maximum(chosen, -1e4)
        out[f"sp_{v}"] = chosen.sum()
        out[f"lnsp_{v}"] = chosen.mean()
        out[f"mtp_{v}"] = chosen.min()
        margins, negents = [], []
        for s in gen.steps:
            lp = view_logps(s, v)
            pr = np.exp(np.sort(lp)[::-1])
            margins.append(pr[0] - (pr[1] if len(pr) > 1 else 0.0))
            pn = pr / pr.sum()
            nz = pn[pn > 0]
            negents.append(float((nz * np.log(nz)).sum()))
        out[f"margin_{v}"] = float(np.mean(margins))
        out[f"negent_mean_{v}"] = float(np.mean(negents))
        out[f"negent_min_{v}"] = float(np.min(negents))
    out["cs_min"] = scorers.cs_min(gen)
    out["cs_avg"] = scorers.cs_avg(gen)
    out["sp_centred"] = math.log(max(scorers.sp_centred(gen), 1e-300))
    out["lnsp_centred"] = scorers.lnsp_centred(gen)
    out["mtp_centred"] = scorers.mtp_centred(gen)
    clean = [math.exp(lp) for lp in gen.logprobs("clean")]
    out["lev_mean"] = scorers.leverage_mean(gen, clean) if sum(1 - x for x in scorers.leverage(gen)) > 0 else np.nan
    out["lev_min"] = scorers.leverage_min(gen, clean)
    out["dec"] = scorers.dec(make_scheme(scheme_name), key, gen) if scheme_name else np.nan
    return out


def tf_scores(tf):
    out = {}
    ent = np.asarray(tf["entropy"], dtype=np.float64)
    out["ent_mean"] = -ent.mean()
    out["ent_max"] = -ent.max()
    out["renyi"] = float(np.mean(tf["renyi_t2"]))
    out["fisher_rao"] = float(np.mean(tf["fisher_rao_t2"]))
    lp, lu = np.asarray(tf["logp"], dtype=np.float64), np.asarray(tf["logp_uncond_chat"], dtype=np.float64)
    ok = np.isfinite(lp) & np.isfinite(lu)
    out["pmi"] = float((lp[ok] - lu[ok]).mean()) if ok.any() else np.nan
    return out


def seq_logp(row, view):
    """Sequence log-prob of a stored answer under p (clean, after top-k) or q, from the record alone."""
    lp = load_row(row).logprobs("clean" if view == "p" else "wm")
    return float(np.maximum(np.asarray(lp), -1e4).sum()), len(lp)


# --- pairwise models -----------------------------------------------------------------------------


class Cache:
    def __init__(self, path):
        self.path = path
        self.data = pickle.load(open(path, "rb")) if path.exists() else {}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(self.data, open(self.path, "wb"))


def device():
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def run_nli(pairs, cache, batch=128):
    """P(contradiction, neutral, entailment) for (premise, hypothesis) pairs, deberta-large-mnli.
    Pairs equal after normalisation are not run and get (0, 0, 1)."""
    todo = sorted({p for p in pairs if p not in cache.data and not same(*p)})
    if todo:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        name = "microsoft/deberta-large-mnli"
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name).to(device()).eval()
        print(f"  NLI: {len(todo)} new pairs", flush=True)
        todo.sort(key=lambda p: len(p[0]) + len(p[1]))
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            enc = tok([a for a, _ in chunk], [b for _, b in chunk], return_tensors="pt", padding=True,
                      truncation=True, max_length=256).to(model.device)
            with torch.no_grad():
                probs = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
            for p, pr in zip(chunk, probs):
                cache.data[p] = pr
            if (i // batch) % 200 == 0:
                print(f"    {i}/{len(todo)}", flush=True)
        cache.save()

    def get(a, b):
        return np.array([0.0, 0.0, 1.0]) if same(a, b) else cache.data[(a, b)]
    return get


def run_embed(texts, cache, batch=256):
    """Mean-pooled, normalised all-MiniLM-L6-v2 embeddings."""
    todo = sorted({t for t in texts if t not in cache.data})
    if todo:
        from transformers import AutoModel, AutoTokenizer
        name = "sentence-transformers/all-MiniLM-L6-v2"
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name).to(device()).eval()
        print(f"  embeddings: {len(todo)} new texts", flush=True)
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
            with torch.no_grad():
                h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            e = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1).clamp_min(1e-9), dim=-1).cpu().numpy()
            for t, v in zip(chunk, e):
                cache.data[t] = v
        cache.save()
    return lambda t: cache.data[t]


def run_bertscore(pairs, cache, batch=64, layer=17):
    """BERTScore F1 with roberta-large layer 17 (the bert_score default), no idf, no rescaling."""
    todo = sorted({p for p in pairs if p not in cache.data and p[0] != p[1]})
    if todo:
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained("roberta-large")
        model = AutoModel.from_pretrained("roberta-large").to(device()).eval()
        texts = sorted({t for p in todo for t in p})
        emb = {}
        print(f"  BERTScore: {len(todo)} new pairs, {len(texts)} texts", flush=True)
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
            with torch.no_grad():
                h = model(**enc, output_hidden_states=True).hidden_states[layer]
            h = torch.nn.functional.normalize(h.float(), dim=-1).cpu()
            for j, t in enumerate(chunk):
                n = int(enc["attention_mask"][j].sum())
                emb[t] = h[j, 1:n - 1] if n > 2 else h[j, :n]  # drop <s> and </s>
        for a, b in todo:
            sim = emb[a] @ emb[b].T
            if sim.numel() == 0:
                cache.data[(a, b)] = 0.0
                continue
            r, p = sim.max(1).values.mean().item(), sim.max(0).values.mean().item()
            cache.data[(a, b)] = 2 * r * p / (r + p) if r + p > 0 else 0.0
        cache.save()
    return lambda a, b: 1.0 if a == b else cache.data[(a, b)]


def rouge_l(a, b):
    x, y = norm(a).split(), norm(b).split()
    if not x or not y:
        return float(x == y)
    dp = [[0] * (len(y) + 1) for _ in range(len(x) + 1)]
    for i in range(len(x)):
        for j in range(len(y)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if x[i] == y[j] else max(dp[i][j + 1], dp[i + 1][j])
    lcs = dp[-1][-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(y), lcs / len(x)
    return 2 * p * r / (p + r)


# --- sampling scorers ----------------------------------------------------------------------------


def clusters(texts, nli):
    """Greedy bidirectional-entailment clustering (Farquhar et al.): argmax entailment both ways."""
    labels, reps = [], []
    for t in texts:
        for c, r in enumerate(reps):
            if nli(t, r).argmax() == 2 and nli(r, t).argmax() == 2:
                labels.append(c)
                break
        else:
            reps.append(t)
            labels.append(len(reps) - 1)
    return labels


def entropy(w):
    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    w = w[w > 0]
    return float(-(w * np.log(w)).sum())


def graph_scores(W):
    """LM-Polygraph Deg, EigV, Ecc as confidences, from a symmetric similarity matrix W (m x m)."""
    m = len(W)
    D = W.sum(1)
    deg = D.mean() / m
    Dm = np.diag(1.0 / np.sqrt(np.maximum(D, 1e-12)))
    L = np.eye(m) - Dm @ W @ Dm
    vals, vecs = np.linalg.eigh(L)
    eigv = -float(np.maximum(0.0, 1.0 - vals).sum())
    k = max(1, int((vals < 0.9).sum()))
    V = vecs[:, :k]
    ecc = -float(np.linalg.norm(V - V.mean(0), axis=1).mean())
    return deg, eigv, ecc


# --- AUROC ---------------------------------------------------------------------------------------


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auroc_matrix(y, s, idx):
    """AUROC for each bootstrap resample (rows of idx), vectorised."""
    out = np.empty(len(idx))
    for b, ii in enumerate(idx):
        out[b] = auroc(y[ii], s[ii])
    return out


# --- main ----------------------------------------------------------------------------------------


def score_model(args, model, out_dir, caches):
    res = ROOT / "results" / args.dataset
    gpath = res / "grades" / f"{model}.gemini.jsonl"
    grades = [json.loads(l) for l in open(gpath)] if gpath.exists() else []
    label = {(g["scheme"], g["id"], g["dup"]): g["correct"] for g in grades if g["correct"] is not None}
    groups = load_answers(res / f"{model}.jsonl.gz")
    if args.limit:
        keep = sorted({k[1] for k in groups})[: args.limit]
        groups = {k: g for k, g in groups.items() if k[1] in keep}
    tf = load_tf(res / f"{model}.tf.jsonl.gz") if args.tf else {}
    n_graded = sum(k in label for k in groups)
    print(f"{args.dataset} {model}: {len(groups)} originals, {n_graded} graded, tf {'yes' if tf else 'no'}", flush=True)

    # pairs for the models
    nli_pairs, bs_pairs, texts = set(), set(), set()
    for g in groups.values():
        o = g["orig"]["text"].strip()
        texts.add(o)
        for v in VARIANTS:
            all_t = [o] + [r["text"].strip() for r in g[v]]
            texts.update(all_t)
            for a in all_t:
                for b in all_t:
                    if not same(a, b):
                        nli_pairs.add((a, b))
            for t in all_t[1:]:
                if t != o:
                    bs_pairs.add((o, t))
    nli = run_nli(nli_pairs, caches["nli"])
    emb = run_embed(texts, caches["emb"])
    bs = run_bertscore(bs_pairs, caches["bs"])

    rows = []
    for (scheme, qid, dup), g in groups.items():
        orig = g["orig"]
        gen = load_row(orig)
        row = {"model": model, "scheme": scheme or "none", "id": qid, "dup": dup,
               "correct": label.get((scheme, qid, dup), np.nan), "n_tokens": len(gen.steps)}
        row.update(single_scores(gen, scheme, orig["key"]))
        if (scheme, qid, dup) in tf:
            row.update(tf_scores(tf[(scheme, qid, dup)]))
        o = orig["text"].strip()
        lp_o = {v: seq_logp(orig, v) for v in ("p", "q")}
        for v in VARIANTS:
            samples = g[v]
            st = [r["text"].strip() for r in samples]
            row[f"{v}.n"] = len(st)
            if not st:
                continue
            all_t = [o] + st
            row[f"{v}.em"] = np.mean([norm(t) == norm(o) for t in st])
            lab = clusters(all_t, nli)
            row[f"{v}.nsets"] = -len(set(lab))
            row[f"{v}.se_discrete"] = -entropy(np.bincount(lab))
            # Salted samples' token ids start with the echoed salt, whose probability is not the
            # answer's: no white-box sampling scores for them.
            lps = {} if v == "salted" else {
                view: [lp_o[view]] + [seq_logp(r, view) for r in samples] for view in ("p", "q")}
            for view in lps:
                w = np.array([math.exp(s / max(n, 1)) for s, n in lps[view]])
                mass = np.bincount(lab, weights=w)
                row[f"{v}.se_{view}"] = -entropy(mass)
                row[f"{v}.mcse_{view}"] = float(np.mean([s for s, _ in lps[view][1:]]))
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
    df.to_csv(out_dir / f"{model}.scores.csv.gz", index=False)
    return df


def auroc_table(df, n_boot, seed=0):
    df = df[df.correct.notna()].astype({"correct": int})  # graded rows only
    meta = {"model", "scheme", "id", "dup", "correct", "n_tokens"} | {f"{v}.n" for v in VARIANTS}
    cols = [c for c in df.columns if c not in meta]
    rng = np.random.default_rng(seed)
    out = []
    for model, dm in df.groupby("model"):
        base = dm[dm.scheme == "none"].set_index(["id", "dup"])
        for scheme in ["none", "KGW", "DiPmark", "Gumbel", "GumbelSoft", "SynthID"]:
            ds = dm[dm.scheme == scheme].set_index(["id", "dup"])
            if ds.empty:
                continue
            common = ds.index.intersection(base.index)
            a, b = ds.loc[common], base.loc[common]
            stable = (a.correct.to_numpy() == b.correct.to_numpy())
            idx = rng.integers(0, len(common), size=(n_boot, len(common)))
            for c in cols:
                if c not in ds or ds[c].isna().all():
                    continue
                rec = {"model": model, "scheme": scheme, "scorer": c, "n": int(ds[c].notna().sum()),
                       "acc": ds.correct.mean(), "auroc": auroc(ds.correct, ds[c])}
                if scheme != "none" and c in base and base[c].notna().any():
                    ya, sa = a.correct.to_numpy(), a[c].to_numpy(dtype=float)
                    yb, sb = b.correct.to_numpy(), b[c].to_numpy(dtype=float)
                    d = auroc(ya, sa) - auroc(yb, sb)
                    boots = auroc_matrix(ya, sa, idx) - auroc_matrix(yb, sb, idx)
                    rec.update({"delta": d, "delta_lo": np.nanpercentile(boots, 2.5),
                                "delta_hi": np.nanpercentile(boots, 97.5),
                                "auroc_stable": auroc(ya[stable], sa[stable]),
                                "auroc_none_stable": auroc(yb[stable], sb[stable])})
                out.append(rec)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="triviaqa")
    p.add_argument("--models", nargs="+", default=None, help="default: every model in results/<dataset>")
    p.add_argument("--tf", action="store_true", help="also the teacher-forced scorers (needs <model>.tf.jsonl.gz)")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--limit", type=int, default=None, help="score only this many questions per model (testing)")
    p.add_argument("--out", default=None, help="output directory; default results/<dataset>/uq")
    args = p.parse_args()
    out_dir = Path(args.out) if args.out else ROOT / "results" / args.dataset / "uq"
    out_dir.mkdir(parents=True, exist_ok=True)
    caches = {k: Cache(out_dir / "cache" / f"{k}.pkl") for k in ("nli", "emb", "bs")}
    res = ROOT / "results" / args.dataset
    models = args.models or sorted(p.name[: -len(".jsonl.gz")] for p in res.glob("*.jsonl.gz")
                                   if not p.name.endswith((".tf.jsonl.gz", ".reflexive.jsonl.gz", ".ptrue_uqlm.jsonl.gz")))
    df = pd.concat([score_model(args, m, out_dir, caches) for m in models], ignore_index=True)
    if df.correct.notna().sum() == 0:
        print("no graded rows: scores written, AUROC skipped")
        return
    tab = auroc_table(df, args.n_boot)
    tab.to_csv(out_dir / "auroc.csv", index=False)
    print(f"wrote {out_dir / 'auroc.csv'} ({len(tab)} rows)")


if __name__ == "__main__":
    main()
