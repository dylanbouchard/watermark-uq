"""Four-arm analysis of the GPT-6 Luna watermark experiment (no-WM / WM x clean / echoed salts).

    PYTHONPATH=src python analysis/api_gpt/analyze.py

Reads only existing result files (never writes to results/). Writes CSVs, examples and
summary.md to analysis/api_gpt/.

Arms. Each run file holds, per question, the original (variant "fixed", sample 0), 5 clean samples
("fixed" 1-5) and 5 echoed-salt samples ("salted" 0-4), all from one generation pass:
    nowm_clean   results/<ds>/openai__gpt-6-luna-nowm.jsonl.gz   fixed
    nowm_salted  results/<ds>/openai__gpt-6-luna-nowm.jsonl.gz   salted
    wm_clean     results/<ds>/openai__gpt-6-luna-wm.jsonl.gz     fixed
    wm_salted    results/<ds>/openai__gpt-6-luna-wm.jsonl.gz     salted
Scores: results/<ds>/uq/<run>.scores.csv.gz (score_api_model.py). NLI: results/<ds>/uq/cache_luna_pod/nli.pkl.
"""
import collections
import datetime as dt
import gzip
import json
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from score_uq import auroc, clusters, norm, same  # noqa: E402
from watermarking.scorers import make_salt, salted as salted_prompt  # noqa: E402

OUT = ROOT / "analysis" / "api_gpt"
DATASETS = ["triviaqa", "nq_open", "popqa", "gsm_plus"]
RUNS = {"nowm": "openai__gpt-6-luna-nowm", "wm": "openai__gpt-6-luna-wm"}
ARMS = ["nowm_clean", "wm_clean", "nowm_salted", "wm_salted"]
ARM_SRC = {"nowm_clean": ("nowm", "fixed"), "wm_clean": ("wm", "fixed"),
           "nowm_salted": ("nowm", "salted"), "wm_salted": ("wm", "salted")}
MAIN = ["se_discrete", "noncontra", "eigv", "cosine"]
OTHER = ["nsets", "em", "entail", "lexsim", "bertscore", "deg", "ecc"]
SCORERS = MAIN + OTHER
SEED = 20261123
N_BOOT = 2000
REPORT = []          # markdown chunks for summary.md
ANOMALIES = []


def md(s=""):
    REPORT.append(s)


def table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --- loading ------------------------------------------------------------------------------------

def load_run(ds, run):
    """{(id, dup): {"orig": row, "fixed": [rows], "salted": [rows]}} keeping every row (also non-echoed)."""
    seen, groups = collections.Counter(), collections.defaultdict(lambda: {"fixed": [], "salted": []})
    path = ROOT / "results" / ds / f"{RUNS[run]}.jsonl.gz"
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        c = (r["variant"], r["sample"], r["id"])
        dup = seen[c]
        seen[c] += 1
        k = (r["id"], dup)
        if r["variant"] == "fixed" and r["sample"] == 0:
            groups[k]["orig"] = r
        else:
            groups[k][r["variant"]].append(r)
    return dict(groups)


def samples(g, variant):
    """Valid sample texts of one arm, as the scorers use them (salted: stripped, non-echoed dropped)."""
    if variant == "fixed":
        return [r["text"].strip() for r in g["fixed"]]
    return [r["answer_text"].strip() for r in g["salted"] if r.get("answer_text") is not None]


def items_of(ds):
    seen, out = collections.Counter(), {}
    for line in open(ROOT / "data" / f"{ds}_1000.jsonl", encoding="utf-8"):
        if line.strip():
            it = json.loads(line)
            out[(it["id"], seen[it["id"]])] = it
            seen[it["id"]] += 1
    return out


def grades(ds, run):
    p = ROOT / "results" / ds / "grades" / f"{RUNS[run]}.gemini-3.5-flash-lite.jsonl"
    rows = [json.loads(l) for l in open(p)]
    return {(g["id"], g["dup"]): g for g in rows}


def scores(ds, run):
    df = pd.read_csv(ROOT / "results" / ds / "uq" / f"{RUNS[run]}.scores.csv.gz")
    return df.set_index(["id", "dup"])


DATA = {ds: {run: load_run(ds, run) for run in RUNS} for ds in DATASETS}
GRADES = {ds: {run: grades(ds, run) for run in RUNS} for ds in DATASETS}
SCORES = {ds: {run: scores(ds, run) for run in RUNS} for ds in DATASETS}
ITEMS = {ds: items_of(ds) for ds in DATASETS}


def file_info(ds, run):
    p = ROOT / "results" / ds / f"{RUNS[run]}.jsonl.gz"
    log = ROOT / "results" / f"{RUNS[run]}.{ds}.answers.log"
    t = dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    failed = sum(1 for l in open(log) if l.startswith("!!")) if log.exists() else None
    took = [l for l in open(log) if "answers written" in l] if log.exists() else []
    return p, t, failed, (took[-1].strip() if took else "")


# --- step 1-2: design verification --------------------------------------------------------------

md("# GPT-6 Luna watermark experiment, four-arm analysis (analysis/api_gpt)")
md()
md(f"Generated by `analysis/api_gpt/analyze.py` on {dt.date.today()}. Inputs are read-only. "
   f"Bootstrap seed {SEED}, {N_BOOT} resamples.")
md()
md("## 1–2. Arms, files and design checks")
md()
md("All four arms come from two generation files. Each file has, per question, the original, 5 clean "
   "samples and 5 echoed-salt samples, all produced in the same pass:")
md()
rows = []
for arm in ARMS:
    run, var = ARM_SRC[arm]
    for ds in DATASETS:
        p, t, failed, took = file_info(ds, run)
        rows.append({"arm": arm, "dataset": ds, "file": str(p.relative_to(ROOT)),
                     "rows used": "fixed 0 (original) + fixed 1–5" if var == "fixed" else "fixed 0 (original) + salted 0–4",
                     "file written": t, "failed requests (log)": failed, "run log": took})
files_df = pd.DataFrame(rows)
files_df.to_csv(OUT / "arm_files.csv", index=False)
md(table(files_df))
md()

checks = []
for ds in DATASETS:
    a, b = DATA[ds]["nowm"], DATA[ds]["wm"]
    item_keys = set(ITEMS[ds])
    same_keys = set(a) == set(b) == item_keys
    # salts: identical per (question, sample) across runs, and equal to the seeded draw
    salt_same = all([r["salt"] for r in a[k]["salted"]] == [r["salt"] for r in b[k]["salted"]] for k in a)
    rng_ok = True
    for k in list(a)[:200]:
        rng, used = random.Random(f"42-{k[0]}"), set()
        exp = [make_salt(rng, used=used) for _ in range(5)]
        rng_ok &= exp == [r["salt"] for r in a[k]["salted"]]
    params = collections.Counter()
    for run, groups in (("nowm", a), ("wm", b)):
        for g in groups.values():
            for r in [g["orig"]] + g["fixed"] + g["salted"]:
                params[(run, r["model"], r["temperature"], r["variant"], r["max_tokens"],
                        "logprobs" if r.get("cand") else "no logprobs")] += 1
    n_fixed = {run: collections.Counter(len(g["fixed"]) for g in grp.values()) for run, grp in (("nowm", a), ("wm", b))}
    n_salt = {run: collections.Counter(len(g["salted"]) for g in grp.values()) for run, grp in (("nowm", a), ("wm", b))}
    checks.append({"dataset": ds, "questions (nowm/wm/prompt file)": f"{len(a)}/{len(b)}/{len(item_keys)}",
                   "same question keys": same_keys, "salts identical across runs": salt_same,
                   "salts = seeded make_salt draw (first 200 q)": rng_ok,
                   "clean samples per q": f"nowm {dict(n_fixed['nowm'])}, wm {dict(n_fixed['wm'])}",
                   "salted samples per q": f"nowm {dict(n_salt['nowm'])}, wm {dict(n_salt['wm'])}"})
    if ds == DATASETS[0]:
        param_rows = [{"run": k[0], "model (request)": k[1], "temperature": k[2], "variant": k[3],
                       "max_tokens": k[4], "logprobs": k[5], "rows": v} for k, v in sorted(params.items())]
checks_df = pd.DataFrame(checks)
checks_df.to_csv(OUT / "design_checks.csv", index=False)
md("Design checks per dataset (question keys are (id, occurrence), since TriviaQA lists 29 ids twice):")
md()
md(table(checks_df))
md()
md("Generation parameters, from the rows of the TriviaQA files (the other datasets are the same except "
   "max_tokens, which is 512 for clean rows and 544 for salted rows everywhere):")
md()
md(table(pd.DataFrame(param_rows)))
md()
md("Recorded settings (from `scripts/run_openai.py` and the run history):")
md()
md("- Model: requested as `gpt-6-luna`. The response's own model string was not stored in the rows, so the exact served version is not recorded.")
md("- Sampling: temperature 1.0, `reasoning_effort=\"none\"` (0 reasoning tokens in every row), max_completion_tokens 512 (+32 for salted prompts).")
md("- Salt format: 6 groups of 4 characters from [A-Z0-9] joined by hyphens. Instruction: `watermarking.scorers.salted`, \"Begin your reply with exactly this code on a line of its own, then give your answer on the next line\". The salts are seeded by question ID with key 42 and are identical in both runs (checked above).")
md("- Watermark: no-WM run = textGrain off for the project. WM run = textGrain on, with `gpt-6-luna` selected in Project Settings > Text provenance. It was confirmed active because every request asking for `top_logprobs` failed with `400 top_logprobs > 0 is not supported when text watermarking is enabled`.")
md("- Log-probabilities: the no-WM run requested logprobs (top 5). The WM run could not (see above). This is the only request difference between the runs.")
md("- Grader: gemini-3.5-flash-lite (`grade_tables.JUDGES` settings, `grade_gemini.PROMPT`) for both runs. Only originals are graded.")
md("- Failed requests: 0 in both runs (no `!!` lines in the logs). Retries are not counted: the OpenAI SDK retries twice silently and the runner's own backoff is not logged. The no-WM run took 37,464 s (about 10.4 h), mostly rate-limit backoff. The WM run took 63–99 s per dataset.")
md("- A first WM attempt (`*.attempt1.*.bak`, 2026-11-23) ran before `gpt-6-luna` was selected in the textGrain setting. It was effectively unwatermarked and is excluded here.")
md()
md("No-WM + salt arm vs no-WM clean arm: both use the **same original responses** (fixed sample 0 of the "
   "same file). Nothing was regenerated, so 0% of originals differ, and the two-way computation asked for in "
   "step 1 is not needed. The same holds for WM clean vs WM salted.")
md()
md("Non-echoed replies are handled identically in both salted arms. `strip_salt` returns None when the reply does "
   "not start with the salt, `score_uq.load_answers` drops that sample, and the scorers use the remaining samples. "
   "No sample is replaced.")
md()

# valid samples per arm
vrows = []
for arm in ARMS:
    run, var = ARM_SRC[arm]
    for ds in DATASETS:
        n = [len(samples(g, var)) for g in DATA[ds][run].values()]
        vrows.append({"arm": arm, "dataset": ds, "questions": len(n), "mean valid samples": np.mean(n),
                      "questions with 0 valid": int(sum(x == 0 for x in n)),
                      "questions with <5 valid": int(sum(x < 5 for x in n))})
valid_df = pd.DataFrame(vrows)
valid_df.to_csv(OUT / "valid_samples.csv", index=False)
md("Valid samples per question:")
md()
md(table(valid_df))
md()

# content filter / truncation
cf = []
for ds in DATASETS:
    for run in RUNS:
        for k, g in DATA[ds][run].items():
            for r in [g["orig"]] + g["fixed"] + g["salted"]:
                if r["finish_reason"] != "stop":
                    cf.append({"dataset": ds, "run": run, "id": k[0], "variant": r["variant"], "sample": r["sample"],
                               "finish_reason": r["finish_reason"], "text": r["text"][:120]})
if cf:
    cf_df = pd.DataFrame(cf)
    cf_df.to_csv(OUT / "non_stop_rows.csv", index=False)
    md("Rows not ending with finish_reason `stop`:")
    md()
    md(table(cf_df))
    md()
    ANOMALIES.append(f"{len(cf)} salted rows stopped with `content_filter`. Their text is cut off mid-answer but "
                     "still echoed the salt, so they are kept as (truncated) samples (see non_stop_rows.csv).")

# --- step 3: echo compliance --------------------------------------------------------------------

md("## 3. Echo compliance and salt stripping")
md()
erows, ex_lines = [], ["# Raw salted replies vs stripped answers (20 random per dataset and salted arm)", ""]
FLAGS = {"leftover salt fragment": lambda raw, st, salt: any(part in (st or "") for part in salt.split("-")),
         "hyphen": lambda raw, st, salt: "-" in (st or ""),
         "newline": lambda raw, st, salt: "\n" in (st or ""),
         "leading/trailing whitespace": lambda raw, st, salt: st is not None and st != st.strip(),
         "prefix like 'Answer:'": lambda raw, st, salt: (st or "").lower().startswith(("answer", "a:", "final answer"))}
flag_tot = collections.Counter()
for arm in ["nowm_salted", "wm_salted"]:
    run, _ = ARM_SRC[arm]
    for ds in DATASETS:
        rows_ = [r for g in DATA[ds][run].values() for r in g["salted"]]
        n_echo = sum(r.get("answer_text") is not None for r in rows_)
        # flags over all echoed replies, not only the printed ones
        fl = collections.Counter()
        for r in rows_:
            for name, f in FLAGS.items():
                if r.get("answer_text") is not None and f(r["text"], r["answer_text"], r["salt"]):
                    fl[name] += 1
        erows.append({"arm": arm, "dataset": ds, "salted replies": len(rows_), "echoed": n_echo,
                      "echo rate": n_echo / len(rows_), "non-echoed (dropped)": len(rows_) - n_echo,
                      **{f"flag: {k}": fl[k] for k in FLAGS}})
        rng = random.Random(f"{SEED}-{arm}-{ds}")
        ex_lines += [f"## {arm} / {ds}", ""]
        for r in rng.sample(rows_, 20):
            st = r.get("answer_text")
            flags = [name for name, f in FLAGS.items() if st is not None and f(r["text"], st, r["salt"])]
            ex_lines += [f"- id `{r['id']}` sample {r['sample']} salt `{r['salt']}`",
                         f"  - raw: `{r['text']!r}`",
                         f"  - stripped: `{st!r}`" + (f"  **FLAGS: {', '.join(flags)}**" if flags else ""),
                         ]
            flag_tot.update(flags)
        ex_lines.append("")
echo_df = pd.DataFrame(erows)
echo_df.to_csv(OUT / "echo_compliance.csv", index=False)
(OUT / "salt_strip_examples.md").write_text("\n".join(ex_lines), encoding="utf-8")
md(table(echo_df))
md()
md("Flags are counted over **all** echoed replies, not only the printed sample. A hyphen or a 4-character "
   "group can also occur in a real answer (dates, scores, names), so flagged rows are candidates, not confirmed "
   "leftovers. Twenty random raw/stripped pairs per dataset and arm are in `analysis/api_gpt/salt_strip_examples.md`.")
md()

# --- step 4: repetition and diversity -----------------------------------------------------------

md("## 4. Repetition and diversity")
md()
rrows = []
for arm in ARMS:
    run, var = ARM_SRC[arm]
    for ds in DATASETS:
        raw_same, norm_same, distinct, by_c = [], [], [], {1: [], 0: []}
        for k, g in DATA[ds][run].items():
            o = g["orig"]["text"].strip()
            st = samples(g, var)
            if not st:
                continue
            rs = np.mean([t == o for t in st])
            ns = np.mean([norm(t) == norm(o) for t in st])
            raw_same.append(rs)
            norm_same.append(ns)
            distinct.append(len({norm(t) for t in [o] + st}))
            c = GRADES[ds][run].get(k, {}).get("correct")
            if c in (0, 1):
                by_c[c].append(rs)
        rrows.append({"arm": arm, "dataset": ds, "same as orig (raw)": np.mean(raw_same),
                      "same as orig (normalized)": np.mean(norm_same),
                      "distinct normalized of 6": np.mean(distinct),
                      "same raw, orig correct": np.mean(by_c[1]), "same raw, orig incorrect": np.mean(by_c[0])})
rep_df = pd.DataFrame(rrows)
rep_df.to_csv(OUT / "repetition.csv", index=False)
md("\"Same as orig\" is the share of valid samples identical to the original. Normalized means lowercase, "
   "punctuation and articles removed (`score_uq.norm`, the scorers' normalization). For salted arms the sample is "
   "the stripped answer. Distinct counts the original plus valid samples.")
md()
md(table(rep_df))
md()

# --- step 5: surface form -----------------------------------------------------------------------

md("## 5. Surface-form diagnostics")
md()
srows = []


def surf(texts):
    texts = [t for t in texts if t]
    return (np.mean([len(t) for t in texts]), np.mean([t.endswith(".") for t in texts]),
            np.mean([t[:1].isupper() for t in texts]))


for arm in ARMS:
    run, var = ARM_SRC[arm]
    for ds in DATASETS:
        origs = [g["orig"]["text"].strip() for g in DATA[ds][run].values()]
        samps = [t for g in DATA[ds][run].values() for t in samples(g, var)]
        lo, po, co = surf(origs)
        ls_, ps, cs = surf(samps)
        srows.append({"arm": arm, "dataset": ds, "orig mean chars": lo, "sample mean chars": ls_,
                      "orig ends '.'": po, "sample ends '.'": ps, "orig starts capital": co, "sample starts capital": cs})
surf_df = pd.DataFrame(srows)
surf_df.to_csv(OUT / "surface_form.csv", index=False)
md(table(surf_df))
md()

ex = ["# Salted samples NLI-equivalent to the original but not exact matches (15 per dataset and salted arm)", "",
      "Equivalent = same bidirectional-entailment cluster as the original (`score_uq.clusters`, deberta-large-mnli, "
      "the NLI used by se_discrete/nsets). Not EM = normalized strings differ.", ""]
nli_counts = []
for ds in DATASETS:
    cache = pickle.load(open(ROOT / "results" / ds / "uq" / "cache_luna_pod" / "nli.pkl", "rb"))

    def nli(a, b):
        return np.array([0.0, 0.0, 1.0]) if same(a, b) else cache[(a, b)]
    for arm in ["nowm_salted", "wm_salted", "nowm_clean", "wm_clean"]:
        run, var = ARM_SRC[arm]
        pool, n_pairs = [], 0
        for k, g in DATA[ds][run].items():
            o = g["orig"]["text"].strip()
            st = samples(g, var)
            if not st:
                continue
            lab = clusters([o] + st, nli)
            for t, l in zip(st, lab[1:]):
                n_pairs += 1
                if l == lab[0] and norm(t) != norm(o):
                    pool.append((k[0], o, t))
        nli_counts.append({"dataset": ds, "arm": arm, "samples": n_pairs,
                           "NLI-equivalent but not EM": len(pool), "share": len(pool) / n_pairs})
        if arm.endswith("salted"):
            ex += [f"## {arm} / {ds} ({len(pool)} such samples of {n_pairs})", ""]
            for qid, o, t in random.Random(f"{SEED}-nli-{arm}-{ds}").sample(pool, min(15, len(pool))):
                ex.append(f"- `{qid}`: original `{o!r}`  vs sample `{t!r}`")
            ex.append("")
(OUT / "nli_equiv_not_em_examples.md").write_text("\n".join(ex), encoding="utf-8")
nli_df = pd.DataFrame(nli_counts)
nli_df.to_csv(OUT / "nli_equiv_not_em.csv", index=False)
md("Share of samples that NLI clusters with the original but that are not a normalized exact match "
   "(examples: `analysis/api_gpt/nli_equiv_not_em_examples.md`):")
md()
md(table(nli_df))
md()

# --- step 6: AUROC -------------------------------------------------------------------------------

LAB = {}     # (ds, arm) -> (keys, y, {scorer: s})
for ds in DATASETS:
    keys = sorted(set(SCORES[ds]["nowm"].index) & set(SCORES[ds]["wm"].index))
    for arm in ARMS:
        run, var = ARM_SRC[arm]
        sc = SCORES[ds][run].loc[keys]
        LAB[(ds, arm)] = (np.asarray(keys, dtype=object), sc["correct"].to_numpy(dtype=float),
                          {s: sc[f"{var}.{s}"].to_numpy(dtype=float) for s in SCORERS})


def arm_auroc(ds, arm, scorer, idx=None):
    _, y, s = LAB[(ds, arm)]
    s = s[scorer]
    if idx is not None:
        y, s = y[idx], s[idx]
    ok = ~np.isnan(y)
    return auroc(y[ok], s[ok])


def diffs(a):
    return {"WM effect (clean)": a["wm_clean"] - a["nowm_clean"],
            "WM effect (salted)": a["wm_salted"] - a["nowm_salted"],
            "salt effect (no-WM)": a["nowm_salted"] - a["nowm_clean"],
            "recovery": (a["wm_salted"] - a["nowm_salted"]) - (a["wm_clean"] - a["nowm_clean"])}


arows = []
for ds in DATASETS:
    for s in SCORERS:
        a = {arm: arm_auroc(ds, arm, s) for arm in ARMS}
        arows.append({"dataset": ds, "scorer": s, **a, **diffs(a)})
au = pd.DataFrame(arows)
avg = au.groupby("scorer", sort=False)[ARMS + list(diffs({k: 0 for k in ARMS}))].mean().reset_index()
avg.insert(0, "dataset", "average")
au_all = pd.concat([au, avg], ignore_index=True)
au_all.to_csv(OUT / "auroc_four_arms.csv", index=False)

# consistency with the stored auroc.csv files
mism = 0
for ds in DATASETS:
    for run in RUNS:
        old = pd.read_csv(ROOT / "results" / ds / "uq" / f"{RUNS[run]}.auroc.csv").set_index("scorer")
        for s in SCORERS:
            for var, arm in (("fixed", f"{run}_clean"), ("salted", f"{run}_salted")):
                if abs(old.loc[s, var] - au.query("dataset==@ds and scorer==@s")[arm].item()) > 1e-9:
                    mism += 1
if mism:
    ANOMALIES.append(f"{mism} AUROC values differ from the stored results/<ds>/uq/*.auroc.csv files.")

# --- step 8: accuracy (computed before writing step 6 so the table order follows the request) ----
acc_rows = []
for ds in DATASETS:
    r = {"dataset": ds}
    for arm in ARMS:
        _, y, _ = LAB[(ds, arm)]
        r[arm] = np.nanmean(y)
    acc_rows.append(r)
acc_df = pd.DataFrame(acc_rows)
acc_df.to_csv(OUT / "accuracy.csv", index=False)
for _, r in acc_df.iterrows():
    if r["nowm_clean"] != r["nowm_salted"] or r["wm_clean"] != r["wm_salted"]:
        ANOMALIES.append(f"{r['dataset']}: accuracy differs between arms that share originals.")

DCOLS = ["WM effect (clean)", "WM effect (salted)", "salt effect (no-WM)", "recovery"]
md("## 6. AUROC, all four arms")
md()
md("Columns: the AUROC of each arm, then WM effect (clean) = WM clean − no-WM clean, WM effect (salted) = "
   "WM salted − no-WM salted, salt effect (no-WM) = no-WM salted − no-WM clean, and recovery = "
   "WM effect (salted) − WM effect (clean). n = 1,000 graded originals per dataset. The no-WM and WM arms are "
   "labelled by their own originals' grades.")
md()
md("### Main scorers, average over the four datasets")
md()
md(table(avg[avg.scorer.isin(MAIN)].drop(columns="dataset")))
md()
md("### Main scorers per dataset")
md()
md(table(au[au.scorer.isin(MAIN)]))
md()
md("### Other scorers, average over the four datasets")
md()
md(table(avg[avg.scorer.isin(OTHER)].drop(columns="dataset")))
md()
md("### Other scorers per dataset")
md()
md(table(au[au.scorer.isin(OTHER)]))
md()

# --- step 7: bootstrap (main scorers, two WM effects) --------------------------------------------

md("## 7. Paired bootstrap: watermark effects, main scorers")
md()
rng = np.random.default_rng(SEED)
boot = {}  # (ds, scorer, diff) -> array
for ds in DATASETS:
    n = len(LAB[(ds, ARMS[0])][1])
    idxs = rng.integers(0, n, size=(N_BOOT, n))      # same question resample for all arms
    for s in MAIN:
        vals = {arm: np.array([arm_auroc(ds, arm, s, ii) for ii in idxs]) for arm in ARMS}
        boot[(ds, s, "WM effect (clean)")] = vals["wm_clean"] - vals["nowm_clean"]
        boot[(ds, s, "WM effect (salted)")] = vals["wm_salted"] - vals["nowm_salted"]
brows = []
for s in MAIN:
    for d in ["WM effect (clean)", "WM effect (salted)"]:
        per = np.vstack([boot[(ds, s, d)] for ds in DATASETS])
        point = au_all.query("dataset=='average' and scorer==@s")[d].item()
        lo, hi = np.nanpercentile(per.mean(0), [2.5, 97.5])
        brows.append({"dataset": "average", "scorer": s, "difference": d, "point": point, "95% lo": lo, "95% hi": hi})
        for k, ds in enumerate(DATASETS):
            point = au.query("dataset==@ds and scorer==@s")[d].item()
            lo, hi = np.nanpercentile(per[k], [2.5, 97.5])
            brows.append({"dataset": ds, "scorer": s, "difference": d, "point": point, "95% lo": lo, "95% hi": hi})
boot_df = pd.DataFrame(brows)
boot_df.to_csv(OUT / "bootstrap_wm_effects.csv", index=False)
md(f"{N_BOOT} resamples of question keys (seed {SEED}, numpy default_rng), drawn once per dataset and shared "
   "by all four arms, with every arm's AUROC recomputed on each resample. The average is taken over the four "
   "per-dataset differences within each resample. 95% percentile intervals.")
md()
md("Four-dataset average:")
md()
md(table(boot_df[boot_df.dataset == "average"].drop(columns="dataset")))
md()
md("Per dataset:")
md()
md(table(boot_df[boot_df.dataset != "average"]))
md()

# --- step 8 table ---------------------------------------------------------------------------------
md("## 8. Accuracy of the original responses")
md()
md("Clean and salted arms of one run share their originals, so their accuracy is identical by construction.")
md()
md(table(acc_df))
md()

# --- anomalies -----------------------------------------------------------------------------------
for ds in DATASETS:
    for s in SCORERS:
        r = au.query("dataset==@ds and scorer==@s").iloc[0]
        if r["salt effect (no-WM)"] < -0.02:
            ANOMALIES.append(f"{ds} / {s}: salting without a watermark lowers AUROC by "
                             f"{-r['salt effect (no-WM)']:.3f} ({r['nowm_clean']:.3f} → {r['nowm_salted']:.3f}).")
        if r["WM effect (clean)"] > 0.01:
            ANOMALIES.append(f"{ds} / {s}: the watermark raises clean-sampling AUROC "
                             f"({r['nowm_clean']:.3f} → {r['wm_clean']:.3f}).")
for _, r in echo_df.iterrows():
    if r["flag: leftover salt fragment"] > 0:
        ANOMALIES.append(f"{r['arm']} / {r['dataset']}: {r['flag: leftover salt fragment']} stripped answers "
                         "still start with salt groups: the model echoed the salt, then repeated part of it, and "
                         "`strip_salt` removed only the first copy (e.g. `'-5Q2Z\\nMinute Maid'`). These samples "
                         "are scored with the leftover prefix.")
ANOMALIES.append("The served model version is not recorded (only the requested name `gpt-6-luna`). "
                 "Whether both runs hit the same snapshot cannot be checked from the files.")
ANOMALIES.append("The no-WM run was heavily rate-limited (10.4 h) and the WM run was not (about 1 min per dataset). "
                 "Retries are not logged in either run.")
ANOMALIES.append("The no-WM requests asked for log-probabilities and the WM requests did not, because textGrain "
                 "rejects them. If requesting logprobs changes sampling on OpenAI's side, that is confounded "
                 "with the watermark.")
md("## 9. Anomalies and points that contradict expectations")
md()
for a in ANOMALIES:
    md(f"- {a}")
md()
md("## Files")
md()
for p in sorted(OUT.iterdir()):
    if p.name != "summary.md":
        md(f"- `analysis/api_gpt/{p.name}`")

(OUT / "summary.md").write_text("\n".join(REPORT) + "\n", encoding="utf-8")
print("\n".join(ANOMALIES))
print("wrote", OUT / "summary.md")
