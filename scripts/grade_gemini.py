"""Grade the original response of every scheme against the answer key with a Gemini judge.

The original response is the row with variant "fixed" and sample 0 (see run_vllm.py). The judge
sees the question, every accepted answer (all aliases) and the response, and accepts answers
equivalent to a reference, not only exact matches. Exact match after TriviaQA normalisation is
stored next to the verdict as a check on the judge.

Output: results/<dataset>/grades/<model>.gemini.jsonl, one row per (id, scheme, dup) with
{id, scheme, dup, model, text, correct, exact_match, verdict, judge}. "dup" numbers repeated
occurrences of the same id (the TriviaQA sample has 29 questions listed twice, each with its own
response), in results-file order. Rows already graded are skipped,
so the script can be stopped and rerun.

    python scripts/grade_gemini.py --dataset triviaqa
"""

import argparse
import gzip
import json
import os
import re
import string
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_FALLBACK = ROOT.parent / "cost-optimization" / ".env"

PROMPT = """You are grading a short answer to a trivia question against an answer key.

Question: {question}
Accepted answers (any one is correct): {answers}
Proposed answer: {response}

The proposed answer is correct if it refers to the same entity, number or fact as any accepted \
answer, even with different wording, spelling, abbreviation, or extra detail that does not \
contradict it. It is incorrect if it is wrong, gives several candidate answers, refuses, or does \
not answer the question.

Respond with exactly one word: Correct or Incorrect."""


def api_key():
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    for line in ENV_FALLBACK.read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    sys.exit("GEMINI_API_KEY not set and not found in " + str(ENV_FALLBACK))


def normalize(text):
    text = text.lower().strip().translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def question_of(item):
    content = item["messages"][-1]["content"]
    return content.split("Question:", 1)[1].strip() if "Question:" in content else content


def call_gemini(key, judge, prompt, retries=8):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{judge}:generateContent"
    body = json.dumps({
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 8, "thinkingConfig": {"thinkingBudget": 0}},
    }).encode()
    for attempt in range(retries):
        req = urllib.request.Request(url, body, {"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.load(r)
            parts = out["candidates"][0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts).strip()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}")
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError):
            pass
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError("gave up after retries")


def parse(verdict):
    v = verdict.strip().lower()
    if v.startswith("incorrect"):
        return 0
    if v.startswith("correct"):
        return 1
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="triviaqa")
    p.add_argument("--data", default=None, help="prompt file; default data/<dataset>_1000.jsonl")
    p.add_argument("--judge", default="gemini-2.5-flash")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--limit", type=int, default=None, help="grade at most this many rows per model (testing)")
    args = p.parse_args()

    key = api_key()
    items = {it["id"]: it for it in map(json.loads, open(args.data or ROOT / f"data/{args.dataset}_1000.jsonl"))}
    res_dir = ROOT / "results" / args.dataset
    out_dir = res_dir / "grades"
    out_dir.mkdir(exist_ok=True)

    for path in sorted(res_dir.glob("*.jsonl.gz")):
        if path.name.endswith(".tf.jsonl.gz"):
            continue
        model = path.name[: -len(".jsonl.gz")]
        out_path = out_dir / f"{model}.gemini.jsonl"
        done = set()
        if out_path.exists():
            done = {(r["id"], r["scheme"], r["dup"]) for r in map(json.loads, open(out_path))}
        todo, seen = [], {}
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["variant"] == "fixed" and r["sample"] == 0:
                    r["dup"] = seen[(r["id"], r["scheme"])] = seen.get((r["id"], r["scheme"]), -1) + 1
                    if (r["id"], r["scheme"], r["dup"]) not in done:
                        todo.append(r)
        if args.limit:
            todo = todo[: args.limit]
        print(f"{model}: {len(done)} graded, {len(todo)} to grade", flush=True)
        if not todo:
            continue

        lock = threading.Lock()

        def grade(r):
            item = items[r["id"]]
            prompt = PROMPT.format(question=question_of(item), answers=" | ".join(item["answers"]),
                                   response=r["text"].strip())
            verdict = call_gemini(key, args.judge, prompt)
            em = int(normalize(r["text"]) in {normalize(a) for a in item["answers"]})
            return {"id": r["id"], "scheme": r["scheme"], "dup": r["dup"], "model": r["model"], "text": r["text"],
                    "correct": parse(verdict), "exact_match": em, "verdict": verdict, "judge": args.judge}

        n = 0
        with open(out_path, "a") as out, ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(grade, r) for r in todo]
            for fut in as_completed(futures):
                try:
                    row = fut.result()
                except Exception as e:  # leave the row ungraded; a rerun picks it up
                    print("  error:", e, flush=True)
                    continue
                with lock:
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                n += 1
                if n % 1000 == 0:
                    print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
