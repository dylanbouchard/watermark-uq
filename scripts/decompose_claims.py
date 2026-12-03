"""Decompose each original response into claims with Gemini, using the paper's decomposition
prompt (arXiv:2602.17431, Listing 5 = uqlm's "zhang_2025" template, pinned verbatim in
data/claim_decomposition_prompt.json) and uqlm's claim parsing.

    GEMINI_API_KEY=... python scripts/decompose_claims.py results/factscore_100w

Only the original response (variant "fixed", sample 0) of every question, under every condition
(no watermark, KGW, DiPmark, Gumbel, SynthID): the AUROC is computed per condition, and each
condition's original is a different text. Originals carry no salt (only the "salted" variant
does), so nothing needs stripping. One row per response:
    {"id", "scheme", "claims": [...], "raw": <model output>, "model", "usage"}
-> <dir>/<model>.claims.jsonl.gz. Resumable: responses already in the output are skipped.
Standard library only; many threads, retries with backoff on 429/5xx.
"""
import argparse
import concurrent.futures as cf
import glob
import gzip
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPT = json.load(open(Path(__file__).resolve().parents[1] / "data" / "claim_decomposition_prompt.json"))
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def prompt(response):
    return PROMPT["before"] + response + PROMPT["after"]


def parse_claims(text):
    """uqlm ResponseDecomposer._get_claims_from_response / _is_none_response, verbatim logic."""
    if re.search(r"###\s*none\b", text.strip(), re.IGNORECASE):
        return []
    matches = re.findall(r"(?:^|\n)\s*###\s*(.+?)(?=\n\s*###|\n\s*$|$)", text, re.MULTILINE | re.DOTALL)
    return [c for c in (re.sub(r"\s+", " ", m.strip()) for m in matches) if c]


def call(model, key, text, thinking, temperature, retries=10):
    config = {"thinkingConfig": {"thinkingLevel": thinking}}
    if temperature is not None:
        config["temperature"] = temperature
    body = json.dumps({"contents": [{"role": "user", "parts": [{"text": prompt(text)}]}],
                       "generationConfig": config}).encode()
    for attempt in range(retries):
        req = urllib.request.Request(URL.format(model=model), data=body, method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)
            parts = out["candidates"][0]["content"].get("parts", [])
            raw = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            return raw, out.get("usageMetadata", {})
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:500]!r}")
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ConnectionError):
            if attempt == retries - 1:
                raise
        time.sleep(min(60, 2 ** attempt) * (0.5 + random.random()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--workers", type=int, default=256)
    ap.add_argument("--thinking", default="minimal", help="Gemini 3 thinkingLevel")
    ap.add_argument("--temperature", type=float, default=None, help="default: the model's own")
    ap.add_argument("--limit", type=int, default=None, help="per answers file, for a trial")
    args = ap.parse_args()
    key = os.environ["GEMINI_API_KEY"]
    totals = {"in": 0, "out": 0, "think": 0}
    for path in sorted(glob.glob(f"{args.dir}/*.jsonl.gz")):
        if path.endswith((".claims.jsonl.gz", ".reflexive.jsonl.gz", ".tf.jsonl.gz")):
            continue
        out = path.removesuffix(".jsonl.gz") + ".claims.jsonl.gz"
        done = set()
        if os.path.exists(out):
            with gzip.open(out, "rt") as f:
                for line in f:
                    try:
                        r = json.loads(line); done.add((r["id"], r["scheme"]))
                    except json.JSONDecodeError:
                        break  # a truncated last line from an interrupted run
        todo = []
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["variant"] == "fixed" and r["sample"] == 0 and (r["id"], r["scheme"]) not in done:
                    todo.append((r["id"], r["scheme"], r.get("text") or ""))
        todo = todo[:args.limit] if args.limit else todo
        print(f"{Path(path).name}: {len(done)} done, {len(todo)} to do", flush=True)
        lock, failed, n = threading.Lock(), [], 0
        with gzip.open(out, "at") as w, cf.ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(call, args.model, key, t, args.thinking, args.temperature): (i, s) for i, s, t in todo}
            for fut in cf.as_completed(futures):
                i, s = futures[fut]
                try:
                    raw, usage = fut.result()
                except Exception as e:
                    failed.append((i, s, str(e)[:200])); continue
                with lock:
                    w.write(json.dumps({"id": i, "scheme": s, "claims": parse_claims(raw), "raw": raw,
                                        "model": args.model, "usage": usage}) + "\n")
                    totals["in"] += usage.get("promptTokenCount", 0)
                    totals["out"] += usage.get("candidatesTokenCount", 0)
                    totals["think"] += usage.get("thoughtsTokenCount", 0)
                    n += 1
                    if n % 1000 == 0:
                        print(f"  {n}/{len(todo)}", flush=True)
        print(f"  wrote {n}; failed {len(failed)}" + (f"; first failure: {failed[0]}" if failed else ""), flush=True)
    print(f"tokens: input {totals['in']:,}, output {totals['out']:,}, thinking {totals['think']:,}")


if __name__ == "__main__":
    main()
