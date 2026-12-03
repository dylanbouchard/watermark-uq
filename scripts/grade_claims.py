"""Grade every claim of every original FActScore response against the entity's Wikipedia article
with Gemini, using uqlm's FactScoreGrader (uqlm/longform/benchmark/factscore_grader.py): its
system prompt FACTSCORE_SYSTEM_PROMPT, its user prompt construct_entailment_prompt (copied
verbatim below, whitespace included), one call per claim, and its _str_to_bool parsing ("yes" in
the lower-cased reply -> supported, else "no" -> unsupported, else unsupported).

    GEMINI_API_KEY=... python scripts/grade_claims.py results/factscore_100w data/factscore_100w.jsonl

The same claim text for the same entity (from different models or conditions) is graded once.
Gemini's implicit cache did not engage in a trial (2k of 1.3M input tokens cached), so by default
each entity gets an explicit cache holding the system prompt and the prompt up to and including
the "Context: <article>" line; each claim's call sends the rest ("Claim: ... Answer only Yes or
No:") as the next user turn. The two parts join to uqlm's prompt exactly, but the model sees two
user turns instead of one. Articles Gemini will not cache (below its minimum size) get uqlm's
prompt as one message. --no-cache sends every prompt as one message. Writes
<model>.claim_grades.jsonl.gz, one row per (question, condition), aligned with its claims file:
    {"id", "scheme", "claims", "supported": [bool], "raw": [str]}
and the per-call cache, <dir>/claim_grades_cache.jsonl.gz (resumable).
"""
import argparse
import concurrent.futures as cf
import glob
import gzip
import importlib.util
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

UQLM = Path(__file__).resolve().parents[2] / "uqlm"
_spec = importlib.util.spec_from_file_location("fp", UQLM / "uqlm" / "utils" / "prompts" / "factscore_prompts.py")
_fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fp)
SYSTEM = _fp.FACTSCORE_SYSTEM_PROMPT
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def construct_entailment_prompt(claim, answer):
    """uqlm FactScoreGrader.construct_entailment_prompt, verbatim."""
    return f"""
            Context: {answer}
            Claim: {claim}
            Is the claim supported by the context above?
            Answer only Yes or No:
            """


def str_to_bool(response):
    """uqlm FactScoreGrader._str_to_bool with strings_to_check=["yes", "no"]."""
    text = response.strip().lower()
    if "yes" in text:
        return True
    return False


CACHE_URL = "https://generativelanguage.googleapis.com/v1beta/cachedContents"


def split_prompt(claim, article):
    """The uqlm prompt cut after the context line: (article part, claim part); joined, they are
    construct_entailment_prompt exactly."""
    full = construct_entailment_prompt(claim, article)
    cut = full.index("\n            Claim: ") + 1
    return full[:cut], full[cut:]


def _post(url, key, payload, method="POST", retries=10):
    data = None if payload is None else json.dumps(payload).encode()
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                body = r.read()
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            if e.code not in (402, 403, 429, 500, 502, 503, 504) or attempt == retries - 1:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:3000]!r}")
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries - 1:
                raise
        time.sleep(min(60, 2 ** attempt) * (0.5 + random.random()))


def create_cache(model, key, article, ttl="3600s"):
    """Explicit cache holding the system prompt and the article part of the user prompt (one user
    turn); None if Gemini refuses it (e.g. below its minimum cacheable size)."""
    context, _ = split_prompt("", article)
    try:
        out = _post(CACHE_URL, key, {"model": f"models/{model}", "ttl": ttl,
                                     "systemInstruction": {"parts": [{"text": SYSTEM}]},
                                     "contents": [{"role": "user", "parts": [{"text": context}]}]}, retries=4)
        return out["name"]
    except RuntimeError as e:
        if "HTTP 400" in str(e):
            return None
        raise


def delete_cache(key, name):
    try:
        _post(f"https://generativelanguage.googleapis.com/v1beta/{name}", key, None, method="DELETE", retries=3)
    except Exception:
        pass  # expires on its own (ttl)


class TokenRate:
    """Keeps estimated input tokens under a per-minute budget. Gemini's paid tier caps input
    tokens per model per minute (GenerateContentPaidTierInputTokensPerModelPerMinute, 4,000,000
    on this account), and cached tokens count toward it."""

    def __init__(self, per_minute):
        self.rate, self.level, self.t, self.lock = per_minute / 60.0, per_minute / 6.0, time.time(), threading.Lock()
        self.cap = per_minute / 6.0  # at most 10 s of budget at once

    def acquire(self, n):
        while True:
            with self.lock:
                now = time.time()
                self.level = min(self.cap, self.level + (now - self.t) * self.rate)
                self.t = now
                if self.level >= n:
                    self.level -= n
                    return
                wait = (n - self.level) / self.rate
            time.sleep(min(wait, 1.0))


RATE = None  # set in main


def estimate_tokens(claim, article):
    return (len(SYSTEM) + len(article) + len(claim) + 200) / 3.6  # ~3.9 chars per token measured


def call(model, key, claim, article, thinking, cache=None, retries=10):
    config = {"thinkingConfig": {"thinkingLevel": thinking}}
    if cache:  # article part from the cache, the claim part as the next user turn
        payload = {"cachedContent": cache, "generationConfig": config,
                   "contents": [{"role": "user", "parts": [{"text": split_prompt(claim, article)[1]}]}]}
    else:  # the uqlm prompt as one message
        payload = {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "generationConfig": config,
                   "contents": [{"role": "user", "parts": [{"text": construct_entailment_prompt(claim, article)}]}]}
    body = json.dumps(payload).encode()
    for attempt in range(retries):
        if RATE:
            RATE.acquire(estimate_tokens(claim, article))
        req = urllib.request.Request(URL.format(model=model), data=body, method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                out = json.load(r)
            parts = out["candidates"][0]["content"].get("parts", [])
            return "".join(p.get("text", "") for p in parts if not p.get("thought")), out.get("usageMetadata", {})
        except urllib.error.HTTPError as e:
            if e.code not in (402, 403, 429, 500, 502, 503, 504) or attempt == retries - 1:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:3000]!r}")
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ConnectionError):
            if attempt == retries - 1:
                raise
        time.sleep(min(60, 2 ** attempt) * (0.5 + random.random()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("prompts", help="FActScore prompts file; answers[0] is the Wikipedia article")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--thinking", default="minimal")
    ap.add_argument("--entities", type=int, default=16, help="entities graded at once")
    ap.add_argument("--per-entity", type=int, default=16, help="parallel calls within an entity")
    ap.add_argument("--limit-entities", type=int, default=None, help="for a trial")
    ap.add_argument("--tokens-per-minute", type=float, default=3_600_000,
                    help="input-token budget (Gemini paid-tier cap here: 4M per model per minute); 0 = no limit")
    ap.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True,
                    help="explicit Gemini cache per article (the prompt then spans two user turns); "
                         "--no-cache sends uqlm's prompt as one message")
    args = ap.parse_args()
    global RATE
    RATE = TokenRate(args.tokens_per_minute) if args.tokens_per_minute else None
    key = os.environ["GEMINI_API_KEY"]
    articles = {json.loads(l)["id"]: json.loads(l)["answers"][0] for l in open(args.prompts)}
    claim_files = sorted(glob.glob(f"{args.dir}/*.claims.jsonl.gz"))
    rows = {f: [json.loads(l) for l in gzip.open(f, "rt")] for f in claim_files}

    cache_path = Path(args.dir) / "claim_grades_cache.jsonl.gz"
    cache = {}
    if cache_path.exists():
        kept, truncated = [], False
        try:
            with gzip.open(cache_path, "rt") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        truncated = True
                        break
                    kept.append(line if line.endswith("\n") else line + "\n")
                    cache[(r["id"], r["claim"])] = r["raw"]
        except (EOFError, OSError):  # a run stopped mid-write leaves an unfinished gzip stream
            truncated = True
        if truncated:  # rewrite the readable part, so later appends are not stranded behind it
            tmp = cache_path.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as w:
                w.writelines(kept)
            tmp.replace(cache_path)
            print(f"recovered {len(kept)} graded claims from an interrupted run", flush=True)
    lock = threading.Lock()
    inner = cf.ThreadPoolExecutor(args.entities * args.per_entity)
    # One answers model at a time; claims already graded (same entity and text, from an earlier
    # model or run) come from the cache.
    for f in claim_files:
        todo = {}
        for r in rows[f]:
            for c in r["claims"]:
                if (r["id"], c) not in cache:
                    todo.setdefault(r["id"], []).append(c)
        todo = {i: list(dict.fromkeys(cs)) for i, cs in todo.items()}
        entities = sorted(todo, key=lambda i: -len(articles[i]))[:args.limit_entities]
        print(f"{Path(f).name}: {sum(len(todo[i]) for i in entities)} claims to grade over "
              f"{len(entities)} entities ({len(cache)} graded so far)", flush=True)
        usage = {"calls": 0, "in": 0, "cached": 0, "out": 0, "think": 0, "failed": 0,
                 "cached_entities": 0, "uncached_entities": 0}

        with gzip.open(cache_path, "at") as w:
            def record(i, c, fut):
                try:
                    raw, u = fut.result()
                except Exception as e:
                    with lock:
                        usage["failed"] += 1
                        if usage["failed"] <= 3:
                            print("  failure:", str(e)[:120].replace("\\n", " "), re.findall(r"quotaId[^,]*", str(e))[:1], flush=True)
                    return
                with lock:
                    cache[(i, c)] = raw
                    w.write(json.dumps({"id": i, "claim": c, "raw": raw, "usage": u}) + "\n")
                    usage["calls"] += 1
                    usage["in"] += u.get("promptTokenCount", 0)
                    usage["cached"] += u.get("cachedContentTokenCount", 0)
                    usage["out"] += u.get("candidatesTokenCount", 0)
                    usage["think"] += u.get("thoughtsTokenCount", 0)
                    if usage["calls"] % 5000 == 0:
                        print(f"  {usage['calls']} graded; cached share {usage['cached'] / max(usage['in'], 1):.0%}", flush=True)

            def entity(i):
                cs = todo[i]
                name = create_cache(args.model, key, articles[i]) if args.cache else None
                with lock:
                    usage["cached_entities" if name else "uncached_entities"] += 1
                futs = [(c, inner.submit(call, args.model, key, c, articles[i], args.thinking, name)) for c in cs]
                for c, fut in futs:
                    record(i, c, fut)
                if name:
                    delete_cache(key, name)

            with cf.ThreadPoolExecutor(args.entities) as outer:
                list(outer.map(entity, entities))
        print(f"  entities with a cache {usage['cached_entities']}, without {usage['uncached_entities']}; "
              f"graded {usage['calls']}, failed {usage['failed']}; tokens: input {usage['in']:,} "
              f"(cached {usage['cached']:,}), output {usage['out']:,}, thinking {usage['think']:,}", flush=True)
        if args.limit_entities:
            continue
        out = f.removesuffix(".claims.jsonl.gz") + ".claim_grades.jsonl.gz"
        missing = 0
        with gzip.open(out, "wt") as w:
            for r in rows[f]:
                raw = [cache.get((r["id"], c)) for c in r["claims"]]
                missing += sum(x is None for x in raw)
                w.write(json.dumps({"id": r["id"], "scheme": r["scheme"], "claims": r["claims"],
                                    "supported": [None if x is None else str_to_bool(x) for x in raw],
                                    "raw": raw}) + "\n")
        print(f"  {Path(out).name}: written, {missing} claims ungraded", flush=True)
    inner.shutdown()

if __name__ == "__main__":
    main()
