"""Consistency scores and AUROC for the ablation samples of run_ablation.py.

    PYTHONPATH=src python scripts/score_ablation.py --dataset triviaqa
    ... --dir results/ablation/triviaqa/limit50      # a pilot of run_ablation.py --limit 50
    ... --arms fixed salt1 salt2 salt4 salt8 salt16 salted fresh --tag saltlen \\
        --contrast salt1 salted --contrast salt1 fresh                    # salt length (3.3)
    ... --dir results/ablation/triviaqa/strength_SynthID-depth10 --export-originals    # strength (3.4), step 1
    ... --dir results/ablation/triviaqa/strength_SynthID-depth10 --arms fixed fresh salted --tag strength   # step 3

Reads
  <folder>/<model>.<arm>.jsonl.gz                     the reference samples (run_ablation.py);
                                                      <folder> is --dir, default results/ablation/<dataset>
  results/<dataset>/table/text.jsonl.gz               the original responses of the main run
  results/<dataset>/table/grades.<judge>.jsonl.gz     their correctness labels
A model is scored once the files of all arms asked for (--arms, default the five arms of 3.1 and
3.2) are there.

Every arm's samples are compared with the same original response, with the functions and formulas
of score_uq.py, and all arms are scored in this one pass. Without a watermark, the fresh arm is the
fixed arm (one procedure; common.unify_clean_sampling does the same).

Writes, into <folder> (with --tag T the names are scores.T.parquet, arms.T.csv and so on, so that
the tables of one ablation do not replace those of another)
  scores.parquet  one row per model, condition and question, with these columns per arm:
                    <arm>.attempts   replies sampled
                    <arm>.first_ok   how many of the first m attempts count (start with their salt)
                    <arm>.n          replies used: the first m that count
                    <arm>.em         share of the used replies equal to the original response
                    <arm>.se_discrete, .noncontra, .eigv, .cosine   the four scores of the paper's tables
                    <arm>.salt_tokens, .sep_tokens   mean number of tokens of the echoed salt, and of
                                     white space after it, in the used replies (files that record them)
                  and promptsalt.leaks: used replies that contain their salt although it was not asked for.
  arms.csv        per model, condition and arm: means of the count columns above, of em, and of
                  cosine as "similarity" (mean cosine similarity of the used replies to the
                  original response).
  auroc.csv       per model, condition, arm and score, for two sets of questions ("all": every
                  labelled question; "complete": only questions with m used replies in every arm
                  asked for and every condition):
                    auroc
                    delta, delta_lo, delta_hi   change against the same arm without a watermark
                    gain, gain_lo, gain_hi      difference to the fixed arm in the same condition
                  The intervals are 95%, from resampling questions (paired: the same resample on
                  both sides). A question without one of the two scores is left out of that difference.
  contrasts.csv   only with --contrast A B (repeatable): AUROC of arm A minus AUROC of arm B in the
                  same condition (diff, diff_lo, diff_hi), same question sets and intervals.
  check_main.csv  this run against the main run on the same original responses (compare_with_main).
                  Look at it after a pilot, before paying for the full run. Default arms only.
  detect.csv      only if the folder holds <model>.detect.jsonl.gz: detection scores per watermark.

Another watermark strength (run_ablation.py --params) has its own original responses, the arm
"orig", and they need their own labels. Three steps, the second one costs judge calls:
  1. --export-originals writes <folder>/table/text.jsonl.gz in the format of export_results.py
     and stops.
  2. python scripts/grade_tables.py --dataset <folder below results/> --judge gemini-3.5-flash-lite
     labels it (its cache and its label file stay inside <folder>).
  3. This script without --export-originals then takes the original responses and labels from
     <folder>/table/ and writes no check_main.csv.
"""
import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import export_results as E  # noqa: E402  the row format of table/text.jsonl.gz
import score_uq as S  # noqa: E402  the scoring functions of the main study, unchanged
from run_ablation import ARMS  # noqa: E402

SCORES = ("se_discrete", "noncontra", "eigv", "cosine")  # the consistency scorers of the paper
KEY = ("model", "scheme", "id", "dup")


def lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        yield from map(json.loads, f)


def load_originals(table, judge):
    """{(model, scheme, id, dup): (original response, its label 1, 0 or None)} from the folder
    `table`: results/<dataset>/table of the main run, or <folder>/table of another strength."""
    label = {tuple(r[k] for k in KEY): r["correct"] for r in lines(table / f"grades.{judge}.jsonl.gz")}
    return {k: (r["response"].strip(), label[k]) for r in lines(table / "text.jsonl.gz")
            for k in [tuple(r[k] for k in KEY)]}


def export_originals(folder, dataset):
    """<folder>/table/text.jsonl.gz from the files <model>.orig.jsonl.gz, in the rows of export_results.py."""
    items = E.items_by_key(ROOT / "data" / f"{dataset}_1000.jsonl")
    rows = [E.text_row(items[(r["id"], r["dup"])], r["model"], (r["scheme"] or "none", r["id"], r["dup"]), r["text"])
            for path in sorted(folder.glob("*.orig.jsonl.gz")) for r in lines(path)]
    if not rows:
        sys.exit(f"no <model>.orig.jsonl.gz in {folder}")
    E.write_text(folder / "table", rows)
    print(f"wrote {folder / 'table' / 'text.jsonl.gz'} ({len(rows)} original responses)")


def load_samples(paths, originals, m):
    """{(model, scheme, id, dup): {arm: {"attempts", "first_ok", "texts", "leaks", "salt_tokens",
    "sep_tokens"}}} from the arm files of one model ({arm: path}). texts: the first m replies that
    count, in sample order. salt_tokens, sep_tokens: what the used replies recorded (may be empty)."""
    replies = collections.defaultdict(lambda: {arm: [] for arm in paths})
    for arm, path in paths.items():
        for r in lines(path):
            key = (r["model"], r["scheme"] or "none", str(r["id"]), r["dup"])
            if key not in originals:
                sys.exit(f"{path.name}: no original response for {key}")
            replies[key][arm].append((r["sample"], r["answer_text"], bool(r.get("salt_in_reply")),
                                      r.get("salt_tokens"), r.get("sep_tokens")))
    groups = {}
    for key, by_arm in replies.items():
        if key[1] == "none" and "fresh" in by_arm:
            by_arm["fresh"] = by_arm["fixed"]
        groups[key] = {}
        for arm, rs in by_arm.items():
            used = [r for r in sorted(rs, key=lambda r: r[0]) if r[1] is not None][:m]
            groups[key][arm] = {"attempts": len(rs), "texts": [r[1].strip() for r in used],
                                "first_ok": sum(r[0] < m and r[1] is not None for r in rs),
                                "leaks": sum(r[2] for r in used),
                                "salt_tokens": [r[3] for r in used if r[3] is not None],
                                "sep_tokens": [r[4] for r in used if r[4] is not None]}
    return groups


def score_set(o, st, nli, emb):
    """The scores of original response `o` against the sample texts `st`: the formulas of
    score_uq.score_model. nli(a, b) and emb(text) come from score_uq.run_nli and run_embed."""
    if not st:
        return dict.fromkeys(("em",) + SCORES, np.nan)
    all_t = [o] + st
    lab = S.clusters(all_t, nli)
    W = np.array([[1.0 if i == j else (nli(a, b)[2] + nli(b, a)[2]) / 2 for j, b in enumerate(all_t)]
                  for i, a in enumerate(all_t)])
    return {"em": np.mean([S.norm(t) == S.norm(o) for t in st]),
            "se_discrete": -S.entropy(np.bincount(lab)),
            "noncontra": np.mean([1 - (nli(o, t)[0] + nli(t, o)[0]) / 2 for t in st]),
            "eigv": S.graph_scores(W)[1],
            "cosine": np.mean([float(emb(o) @ emb(t)) for t in st])}


def score(groups, originals, caches):
    """The rows of scores.parquet for one model."""
    sets = [[originals[key][0]] + g["texts"] for key, by_arm in groups.items() for g in by_arm.values()]
    nli = S.run_nli({(a, b) for t in sets for a in t for b in t if not S.same(a, b)}, caches["nli"])
    emb = S.run_embed({x for t in sets for x in t}, caches["emb"])
    rows = []
    for key, by_arm in groups.items():
        o, correct = originals[key]
        row = {**dict(zip(KEY, key)), "correct": np.nan if correct is None else correct}
        for arm, g in by_arm.items():
            row.update({f"{arm}.attempts": g["attempts"], f"{arm}.first_ok": g["first_ok"], f"{arm}.n": len(g["texts"])})
            row.update({f"{arm}.{k}": v for k, v in score_set(o, g["texts"], nli, emb).items()})
            for name in ("salt_tokens", "sep_tokens"):
                if g.get(name):
                    row[f"{arm}.{name}"] = np.mean(g[name])
        if "promptsalt" in by_arm:
            row["promptsalt.leaks"] = by_arm["promptsalt"]["leaks"]
        rows.append(row)
    return pd.DataFrame(rows)


def arm_table(df, m, arms=ARMS):
    """arms.csv: how the sampling went, and how much the samples repeat the original response."""
    out = []
    for (model, scheme), d in df.groupby(["model", "scheme"]):
        for arm in arms:
            rec = {"model": model, "scheme": scheme, "arm": arm, "questions": len(d),
                   "attempts_per_question": d[f"{arm}.attempts"].mean(),
                   "first_ok_share": d[f"{arm}.first_ok"].mean() / m,
                   "complete_share": (d[f"{arm}.n"] == m).mean(), "em": d[f"{arm}.em"].mean(),
                   "similarity": d[f"{arm}.cosine"].mean(),
                   "leak_share": d["promptsalt.leaks"].sum() / d["promptsalt.n"].sum() if arm == "promptsalt" else np.nan}
            if f"{arm}.salt_tokens" in d:
                rec.update({"salt_tokens": d[f"{arm}.salt_tokens"].mean(), "sep_tokens": d[f"{arm}.sep_tokens"].mean()})
            out.append(rec)
    return pd.DataFrame(out)


def compare_with_main(df, dataset):
    """check_main.csv: means of this run and of the main run's stored values (table/scores.parquet)
    over the same original responses, per model and condition. The fixed and fresh arms repeat
    procedures of the main run, and salted.first_ok counts what the main run stored as salted.n,
    so each pair should agree within sampling noise (diff within about 2 se). A clear gap means
    this machine does not sample as the main run's did (model version, vLLM version, chat
    template), and the new samples should not be paired with the old original responses."""
    here = df.set_index(list(KEY))
    main = pd.read_parquet(ROOT / "results" / dataset / "table" / "scores.parquet").set_index(list(KEY)).reindex(here.index)
    pairs = [(f"{arm}.{name}",) * 2 for arm in ("fixed", "fresh") for name in ("em",) + SCORES] + [("salted.first_ok", "salted.n")]
    out = []
    for (model, scheme), rows in here.groupby(["model", "scheme"]).indices.items():
        for mine, stored in pairs:
            a, b = here[mine].to_numpy(float)[rows], main[stored].to_numpy(float)[rows]
            out.append({"model": model, "scheme": scheme, "column": mine, "questions": len(rows), "this_run": np.nanmean(a),
                        "main_run": np.nanmean(b), "diff": np.nanmean(a - b), "se": np.nanstd(a - b) / np.sqrt(len(rows))})
    return pd.DataFrame(out)


def change(ya, sa, yb, sb, n_boot, rng):
    """AUROC of (labels ya, scores sa) minus AUROC of (yb, sb), two lists over the same questions,
    and its 95% interval (see the top). Returns (difference, low, high)."""
    ok = np.isfinite(sa) & np.isfinite(sb)
    if not ok.any():
        return np.nan, np.nan, np.nan
    ya, sa, yb, sb = ya[ok], sa[ok], yb[ok], sb[ok]
    idx = rng.integers(0, len(ya), size=(n_boot, len(ya)))
    boots = S.auroc_matrix(ya, sa, idx) - S.auroc_matrix(yb, sb, idx)
    return S.auroc(ya, sa) - S.auroc(yb, sb), np.nanpercentile(boots, 2.5), np.nanpercentile(boots, 97.5)


def question_sets(df, m, arms):
    """(model, "all" or "complete", its labelled rows indexed by id and dup), model by model."""
    df = df[df.correct.notna()].astype({"correct": int})
    for model, dm in df.groupby("model"):
        dm = dm.set_index(["id", "dup"])
        # per question: m used replies in every arm and condition
        full = (dm[[f"{arm}.n" for arm in arms]] == m).all(axis=1).groupby(level=[0, 1]).all()
        yield model, "all", dm
        yield model, "complete", dm[full.reindex(dm.index).to_numpy()]


def auroc_table(df, m, n_boot, seed=0, arms=ARMS):
    """auroc.csv from the rows of scores.parquet."""
    rng, out = np.random.default_rng(seed), []
    for model, questions, d in question_sets(df, m, arms):
        base = d[d.scheme == "none"]
        for scheme, a in d.groupby("scheme"):
            b, y = base.reindex(a.index), a.correct.to_numpy()
            for arm in arms:
                if scheme == "none" and arm == "fresh":
                    continue  # it is the fixed arm
                for score_name in SCORES:
                    s = a[f"{arm}.{score_name}"].to_numpy(float)
                    rec = {"model": model, "scheme": scheme, "arm": arm, "scorer": score_name,
                           "questions": questions, "n": int(np.isfinite(s).sum()), "auroc": S.auroc(y, s)}
                    if scheme != "none":
                        rec["delta"], rec["delta_lo"], rec["delta_hi"] = change(
                            y, s, b.correct.to_numpy(float), b[f"{arm}.{score_name}"].to_numpy(float), n_boot, rng)
                    if arm != "fixed" and "fixed" in arms:
                        rec["gain"], rec["gain_lo"], rec["gain_hi"] = change(
                            y, s, y, a[f"fixed.{score_name}"].to_numpy(float), n_boot, rng)
                    out.append(rec)
    return pd.DataFrame(out)


def contrast_table(df, m, pairs, n_boot, seed=0, arms=ARMS):
    """contrasts.csv: AUROC of arm `a` minus AUROC of arm `b` for every pair (a, b) of `pairs`."""
    rng, out = np.random.default_rng(seed), []
    for model, questions, d in question_sets(df, m, arms):
        for scheme, rows in d.groupby("scheme"):
            y = rows.correct.to_numpy()
            for a, b in pairs:
                for score_name in SCORES:
                    diff, lo, hi = change(y, rows[f"{a}.{score_name}"].to_numpy(float),
                                          y, rows[f"{b}.{score_name}"].to_numpy(float), n_boot, rng)
                    out.append({"model": model, "scheme": scheme, "arm": a, "minus": b, "scorer": score_name,
                                "questions": questions, "diff": diff, "diff_lo": lo, "diff_hi": hi})
    return pd.DataFrame(out)


def detect_table(folder):
    """detect.csv: per model and watermark, how clearly the long answers of run_ablation.py --detect
    carry the watermark (z under the right key) and how unmarked text scores (z under another key)."""
    out = []
    for path in sorted(folder.glob("*.detect.jsonl.gz")):
        d = pd.DataFrame([{k: r[k] for k in ("model", "scheme", "z", "z_wrong_key")} | {"params": json.dumps(r["params"])}
                          for r in lines(path)])
        for (model, scheme, params), g in d.groupby(["model", "scheme", "params"]):
            out.append({"model": model, "scheme": scheme, "params": params, "answers": len(g),
                        "z_mean": g.z.mean(), "z_above_4": (g.z > 4).mean(),
                        "wrong_key_z_mean": g.z_wrong_key.mean(), "wrong_key_above_4": (g.z_wrong_key > 4).mean()})
    return pd.DataFrame(out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--judge", default="gemini-3.5-flash-lite", help="whose labels to use")
    p.add_argument("--m", type=int, default=5, help="replies used per question and arm, as in run_ablation.py")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--dir", default=None, help="folder of the arm files; default results/ablation/<dataset>")
    p.add_argument("--arms", nargs="+", default=list(ARMS), help="the arms to score and compare")
    p.add_argument("--tag", default=None, help="put this into the names of the files written")
    p.add_argument("--contrast", nargs=2, action="append", default=[], metavar=("ARM", "MINUS"),
                   help="also write contrasts.csv with AUROC of ARM minus AUROC of MINUS (repeatable)")
    p.add_argument("--export-originals", action="store_true", help="write <folder>/table/text.jsonl.gz and stop")
    args = p.parse_args(argv)
    folder = Path(args.dir).resolve() if args.dir else ROOT / "results" / "ablation" / args.dataset
    arms = tuple(args.arms)
    if args.export_originals:
        return export_originals(folder, args.dataset)

    def name(base, ext):
        return folder / (f"{base}.{args.tag}.{ext}" if args.tag else f"{base}.{ext}")

    own = any(folder.glob("*.orig.jsonl.gz"))  # another strength: its own original responses and labels
    table = folder / "table" if own else ROOT / "results" / args.dataset / "table"
    missing = [f for f in ("text.jsonl.gz", f"grades.{args.judge}.jsonl.gz") if not (table / f).exists()]
    if missing:
        sys.exit(f"{table} has no {' and no '.join(missing)}" + (": see the three steps at the top of this script" if own else ""))

    files = collections.defaultdict(dict)  # model -> {arm: path}
    for path in sorted(folder.glob("*.jsonl.gz")):
        model, arm = path.name[: -len(".jsonl.gz")].rsplit(".", 1)
        if arm in arms:
            files[model][arm] = path
    originals = load_originals(table, args.judge)
    caches = {k: S.Cache(folder / "cache" / f"{k}.pkl") for k in ("nli", "emb")}
    frames = []
    for model, paths in files.items():
        if len(paths) < len(arms):
            print(f"{model}: skipped, no file yet for {sorted(set(arms) - set(paths))}", flush=True)
            continue
        groups = load_samples({arm: paths[arm] for arm in arms}, originals, args.m)  # in the order asked for
        print(f"{model}: {len(groups)} original responses with samples", flush=True)
        frames.append(score(groups, originals, caches))
    if not frames:
        sys.exit(f"no model with all arms in {folder}")
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(name("scores", "parquet"), index=False)
    table_of_arms = arm_table(df, args.m, arms)
    table_of_arms.to_csv(name("arms", "csv"), index=False)
    print(table_of_arms.round(3).to_string(index=False))
    written = ["scores", "arms", "auroc"]
    if not own and arms == ARMS:
        check = compare_with_main(df, args.dataset)
        check.to_csv(name("check_main", "csv"), index=False)
        print(check.round(3).to_string(index=False))
        written.append("check_main")
    auroc_table(df, args.m, args.n_boot, arms=arms).to_csv(name("auroc", "csv"), index=False)
    if args.contrast:
        contrast_table(df, args.m, args.contrast, args.n_boot, arms=arms).to_csv(name("contrasts", "csv"), index=False)
        written.append("contrasts")
    detect = detect_table(folder)
    if len(detect):
        detect.to_csv(name("detect", "csv"), index=False)
        print(detect.round(2).to_string(index=False))
        written.append("detect")
    print(f"wrote {', '.join(written)} ({len(df)} score rows) in {folder}")


if __name__ == "__main__":
    main()
