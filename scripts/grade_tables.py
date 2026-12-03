"""Grade every response in results/<dataset>/table/text.jsonl.gz with a Gemini judge and the prompt of grade_gemini.py.

    python scripts/grade_tables.py --dataset nq_open --judge gemini-3.5-flash-lite --dry-run    # counts, no calls
    python scripts/grade_tables.py --dataset nq_open --judge gemini-3.5-flash-lite --limit 100  # a pilot
    python scripts/grade_tables.py --dataset nq_open --judge gemini-3.5-flash-lite              # everything

grade_gemini.py reads the raw answer files, which stay on the GPU machine. The table written by
export_results.py holds what the judge needs (question, accepted answers, response), so this
script grades the table instead. The prompt and the verdict parser are those of grade_gemini.py.

Judges (--judge)
  gemini-2.5-flash        the judge of grade_gemini.py, with its request settings. From 1 December
                          2026 Google answers requests for it with another model. The labels already
                          in table/scores.parquet were made by this judge: they are kept, and reused
                          for other rows with the same prompt.
  gemini-3.5-flash-lite   every row is judged; no existing label is reused.

Each distinct prompt (question + accepted answers + response) is judged once per judge, and the
verdict is copied to every row with that prompt.

Writes, per judge
  results/<dataset>/grades/judge_cache.<judge>.jsonl   one line per call, appended as calls finish.
                                                       A rerun skips them. Git-ignored: the only
                                                       copy of paid work.
  results/<dataset>/table/grades.<judge>.jsonl.gz      one row per row of text.jsonl.gz, same order:
      model, scheme, id, dup, correct (1, 0 or null), exact_match, verdict, judge, judge_version,
      source ("judge": made by this script; "scores.parquet": a label that was already there).
      Written only when no call is left to make.

The API key comes from the environment variable GEMINI_API_KEY, or from a line GEMINI_API_KEY=...
in the file .env at the top of the repository (git-ignored).
"""
import argparse
import datetime
import gzip
import hashlib
import http.client
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from grade_gemini import PROMPT, normalize, parse  # noqa: E402  the judge's prompt and parser, unchanged

# Judge model -> its request settings. For 2.5 Flash they are those of grade_gemini.call_gemini
# (thinking off). 3.5 Flash-Lite rejects that thinking setting; its lowest level is "minimal". Its
# answer is restricted to the two verdict words, with a fixed seed: in a pilot of 506 prompts without
# these two settings it started to solve the problem instead of answering in 20 of 100 GSM-Plus
# prompts, and 27 verdicts changed when the same prompt was asked twice; with them, none did.
JUDGES = {
    "gemini-2.5-flash": {"temperature": 0, "maxOutputTokens": 8, "thinkingConfig": {"thinkingBudget": 0}},
    "gemini-3.5-flash-lite": {"temperature": 0, "seed": 0, "maxOutputTokens": 8,
                              "thinkingConfig": {"thinkingLevel": "minimal"},
                              "responseMimeType": "text/x.enum",
                              "responseSchema": {"type": "STRING", "enum": ["Correct", "Incorrect"]}},
}
SCORES_JUDGE = "gemini-2.5-flash"  # the judge behind the labels already in table/scores.parquet
KEY = ["model", "scheme", "id", "dup"]


def api_key():
    key, env = os.environ.get("GEMINI_API_KEY"), ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key:
        sys.exit(f"No key: set GEMINI_API_KEY, or put a line GEMINI_API_KEY=... in {env}")
    return key


def prompt_of(row):
    return PROMPT.format(question=row["question"], answers=" | ".join(row["answers"]),
                         response=row["response"].strip())


def digest(prompt):
    return hashlib.sha1(prompt.encode()).hexdigest()


def ask(key, judge, prompt, retries=8):
    """One call to `judge`. Rate limits, server errors and network errors are retried after a wait.
    A reply without text is returned as it is, with the API's reason."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{judge}:generateContent"
    body = json.dumps({"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                       "generationConfig": JUDGES[judge]}).encode()
    for attempt in range(retries):
        req = urllib.request.Request(url, body, {"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}")
        except (OSError, http.client.HTTPException, ValueError):  # connection trouble or a broken reply
            pass
        else:
            candidate = (out.get("candidates") or [{}])[0]
            parts = candidate.get("content", {}).get("parts", [])
            usage = out.get("usageMetadata", {})
            return {"verdict": "".join(p.get("text", "") for p in parts if not p.get("thought")).strip(),
                    "judge_version": out.get("modelVersion"),
                    "reason": candidate.get("finishReason") or out.get("promptFeedback", {}).get("blockReason"),
                    "tokens_in": usage.get("promptTokenCount", 0),
                    "tokens_out": usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)}
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError("gave up after retries")


def grade_of(label, call, judge):
    """The label columns of one row: a label from scores.parquet, else a judge call, else empty."""
    if label is not None:
        return {"correct": label, "verdict": None, "judge": None, "judge_version": None, "source": "scores.parquet"}
    if call:
        return {"correct": call["correct"], "verdict": call["verdict"], "judge": judge,
                "judge_version": call["judge_version"], "source": "judge"}
    return {"correct": None, "verdict": None, "judge": None, "judge_version": None, "source": None}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--judge", required=True, choices=list(JUDGES))
    p.add_argument("--limit", type=int, default=None, help="make at most this many calls, a random sample (pilot)")
    # 8 parallel calls stay under a limit of 1,000 calls per minute (2.5 Flash on a Tier 1 key). With
    # 32, calls were refused so often that one ran out of retries and stopped the run.
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--dry-run", action="store_true", help="print the counts and three prompts; no calls")
    args = p.parse_args(argv)

    table = ROOT / "results" / args.dataset / "table"
    out_path = table / f"grades.{args.judge}.jsonl.gz"
    rows = [json.loads(line) for line in gzip.open(table / "text.jsonl.gz", "rt", encoding="utf-8")]
    keys = [digest(prompt_of(r)) for r in rows]

    # Labels that exist already, if this judge made them: per row (old), and per prompt (known) for
    # other rows with that prompt.
    old = {}
    if args.judge == SCORES_JUDGE and (table / "scores.parquet").exists():
        df = pd.read_parquet(table / "scores.parquet")[KEY + ["correct"]].dropna(subset=["correct"])
        old = {(m, s, i, int(d)): int(c) for m, s, i, d, c in df.itertuples(index=False)}
    known = {}
    for r, k in zip(rows, keys):
        label = old.get(tuple(r[f] for f in KEY))
        if label is not None and known.setdefault(k, label) != label:
            print(f"warning: one prompt has two different labels in scores.parquet ({r['id']})")

    cache_path = ROOT / "results" / args.dataset / "grades" / f"judge_cache.{args.judge}.jsonl"
    cache = {}
    if cache_path.exists():
        cache = {c["prompt_sha1"]: c for c in map(json.loads, cache_path.read_text().splitlines())}
    todo = {k: prompt_of(r) for r, k in zip(rows, keys) if k not in known and k not in cache}
    print(f"{args.dataset}, {args.judge}: {len(rows)} rows, {len(old)} labels taken from scores.parquet, "
          f"{len(cache)} calls in the cache, {len(todo)} calls to make", flush=True)
    if args.dry_run:
        for prompt in list(todo.values())[:3]:
            print("-" * 80 + "\n" + prompt)
        return
    todo = list(todo.items())
    complete = args.limit is None or args.limit >= len(todo)
    if not complete:
        todo = random.Random(0).sample(todo, args.limit)

    if todo:
        key = api_key()
        cache_path.parent.mkdir(exist_ok=True)
        unparsed, no_text, tokens_in, tokens_out, start = [], 0, 0, 0, time.time()
        with open(cache_path, "a") as out, ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(ask, key, args.judge, prompt): k for k, prompt in todo}
            for n, fut in enumerate(as_completed(futures), 1):
                try:
                    res = fut.result()
                    if res["judge_version"] != args.judge:
                        raise RuntimeError(f"the API answered as {res['judge_version']!r}, not {args.judge!r}")
                except Exception as e:  # a wrong key, a used-up quota or another model: stop; a rerun resumes
                    pool.shutdown(cancel_futures=True)
                    sys.exit(f"stopped after {n - 1} calls: {e}")
                tokens_in += res.pop("tokens_in")
                tokens_out += res.pop("tokens_out")
                res["correct"] = parse(res["verdict"])
                if res["verdict"] and res["correct"] is None:  # neither Correct nor Incorrect: asked again on a rerun
                    unparsed.append(res["verdict"])
                    continue
                no_text += not res["verdict"]
                cache[futures[fut]] = {"prompt_sha1": futures[fut], **res,
                                       "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
                out.write(json.dumps(cache[futures[fut]]) + "\n")
                out.flush()
                if n % 1000 == 0:
                    print(f"  {n}/{len(todo)} calls, {n / (time.time() - start) * 60:.0f} per minute", flush=True)
        print(f"{len(todo)} calls in {time.time() - start:.0f} s; tokens in {tokens_in}, out {tokens_out}; "
              f"no text returned: {no_text}; neither Correct nor Incorrect: {len(unparsed)} {unparsed[:20]}")
    if not complete:
        print(f"calls are left to make, so {out_path.name} is not written yet")
        return

    labelled = 0
    with gzip.open(out_path, "wt", encoding="utf-8") as out:
        for r, k in zip(rows, keys):
            row_key = {f: r[f] for f in KEY}
            grade = grade_of(old.get(tuple(row_key.values()), known.get(k)), cache.get(k), args.judge)
            exact = int(normalize(r["response"]) in {normalize(a) for a in r["answers"]})
            labelled += grade["correct"] is not None
            out.write(json.dumps({**row_key, "correct": grade.pop("correct"), "exact_match": exact, **grade}) + "\n")
    print(f"wrote {out_path}: {len(rows)} rows, {labelled} with a label, {len(rows) - labelled} without")


if __name__ == "__main__":
    main()
