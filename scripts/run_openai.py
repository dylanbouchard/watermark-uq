"""Clean and echoed-salt sampling with an OpenAI model through the Chat Completions API, the same
experiment as scripts/run_anthropic.py. Whether the output carries OpenAI's text watermark
(textGrain) is set per project in the OpenAI dashboard, not per request, so it is decided by the
key's project. Rows also store each answer token's log-probability and its top --top-logprobs
candidates (the API returns at most 5 for gpt-6-luna).

    python scripts/run_openai.py --model gpt-6-luna --concurrency 256 \\
        --job data/triviaqa_1000.jsonl results/triviaqa/openai__gpt-6-luna.jsonl.gz 512 ...

Per question, the same rows as scripts/run_vllm.py writes for scheme None:
    variant "fixed":  the original response (sample 0) and n-1 more (clean sampling);
    variant "salted": m responses, each told to start with its own random code (echoed-salt
                      sampling, same salts and prompt as run_vllm.py); "answer_text" is the reply
                      without it (None if the code was not echoed).
Sampling at temperature 1.0 with reasoning_effort "none" (--reasoning-effort '' omits it). Reads
the key (--key-name, default OPENAI_API_KEY) from the environment or --env-file. Works with any
OpenAI-compatible endpoint via --base-url (e.g. xAI Grok: https://api.x.ai/v1). Each row records the
served model string and the x-watermark response header (xAI sets it; None elsewhere). Resumable: rows already in OUT.part are skipped.
"""
import argparse
import asyncio
import collections
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermarking.scorers import make_salt, salted, strip_salt  # noqa: E402

import openai  # noqa: E402


def api_key(env_file, name="OPENAI_API_KEY"):
    if os.environ.get(name):
        return os.environ[name]
    for line in Path(env_file).read_text().splitlines():
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1].strip().strip("'\"")
    sys.exit(f"{name} not set and not in {env_file}")


def requests_for(item, args, max_tokens):
    """(variant, sample, salt, messages, max_tokens) of every answer to one question."""
    out = [("fixed", i, None, item["messages"], max_tokens) for i in range(args.n)]
    rng = random.Random(f"{args.key}-{item.get('id')}")  # same salts as run_vllm.py
    used = set()
    for i in range(args.m):
        salt = make_salt(rng, used=used)
        messages = [dict(m) for m in item["messages"]]
        messages[-1]["content"] = salted(messages[-1]["content"], salt)
        out.append(("salted", i, salt, messages, max_tokens + 32))
    return out


async def call(client, sem, args, messages, max_tokens):
    async with sem:
        for attempt in range(12):
            try:
                raw = await client.chat.completions.with_raw_response.create(
                    model=args.model, max_completion_tokens=max_tokens, messages=messages,
                    temperature=1.0,
                    **({"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}),
                    # textGrain-watermarked projects reject log-probabilities (400)
                    **({"logprobs": True, "top_logprobs": args.top_logprobs} if args.top_logprobs else {}))
                return raw.parse(), raw.headers.get("x-watermark")
            except (openai.RateLimitError, openai.InternalServerError,
                    openai.APIConnectionError, openai.APITimeoutError):
                await asyncio.sleep(min(2 ** attempt, 60) * (0.5 + random.random() / 2))
        raise RuntimeError("gave up after 12 attempts")


async def run_job(client, sem, args, prompts_path, out_path, max_tokens):
    items = [json.loads(line) for line in open(prompts_path, encoding="utf-8") if line.strip()]
    dataset = Path(prompts_path).stem
    part = Path(str(out_path) + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    done = collections.Counter()  # a Counter: TriviaQA lists some ids twice, each needs its own rows
    if part.exists():
        for line in open(part, encoding="utf-8"):
            try:
                r = json.loads(line)
                done[(r["id"], r["variant"], r["sample"])] += 1
            except json.JSONDecodeError:
                pass
    todo = []
    for item in items:
        for req in requests_for(item, args, max_tokens):
            k = (item.get("id"), req[0], req[1])
            if done[k] > 0:
                done[k] -= 1
            else:
                todo.append((item, req))
    print(f"{dataset}: {sum(1 for _ in open(part)) if part.exists() else 0} rows already done, {len(todo)} to go", flush=True)
    t0, n_done, n_err = time.time(), 0, 0

    with open(part, "a", encoding="utf-8") as out:
        async def one(item, req):
            nonlocal n_done, n_err
            variant, i, salt, messages, tokens = req
            try:
                resp, wm_header = await call(client, sem, args, messages, tokens)
            except Exception as e:  # noqa: BLE001  (logged; a rerun fills the gap)
                n_err += 1
                print(f"!! {item.get('id')} {variant} {i}: {e!r}"[:300], flush=True)
                return
            choice = resp.choices[0]
            text = choice.message.content or ""
            lp = choice.logprobs.content if choice.logprobs and choice.logprobs.content else []
            row = {"id": item.get("id"), "variant": variant, "sample": i, "scheme": None,
                   "key": args.key, "salt": salt, "max_tokens": tokens, "model": args.model,
                   "dataset": dataset, "temperature": 1.0, "text": text,
                   "finish_reason": choice.finish_reason, "served_model": resp.model,
                   "x_watermark": wm_header,
                   "input_tokens": resp.usage.prompt_tokens, "output_tokens": resp.usage.completion_tokens,
                   "reasoning_tokens": getattr(resp.usage.completion_tokens_details, "reasoning_tokens", None),
                   "tokens": [t.token for t in lp], "logp": [t.logprob for t in lp],
                   "cand": [[c.token for c in t.top_logprobs] for t in lp],
                   "cand_logp": [[c.logprob for c in t.top_logprobs] for t in lp]}
            if salt is not None:
                row["answer_text"] = strip_salt(text, salt)
            out.write(json.dumps(row) + "\n")
            n_done += 1
            if n_done % 2000 == 0:
                out.flush()
                print(f"  {dataset}: {n_done}/{len(todo)}  {n_done / (time.time() - t0):.0f}/s", flush=True)

        await asyncio.gather(*(one(item, req) for item, req in todo))

    if n_err:
        print(f"{dataset}: {n_err} requests failed; rerun to fill them in. {part} kept.", flush=True)
        return
    rows = [json.loads(line) for line in open(part, encoding="utf-8")]
    order = {item.get("id"): k for k, item in enumerate(items)}
    rows.sort(key=lambda r: (order[r["id"]], r["variant"] != "fixed", r["variant"], r["sample"]))
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    part.unlink()
    print(f"{dataset} none: {len(rows)} answers written ({time.time() - t0:.0f}s)", flush=True)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--top-logprobs", type=int, default=5)
    parser.add_argument("--env-file", default=str(ROOT.parent / "cost-optimization" / ".env"))
    parser.add_argument("--base-url", default=None, help="e.g. https://api.x.ai/v1 for Grok")
    parser.add_argument("--key-name", default="OPENAI_API_KEY", help="env var / .env line holding the key")
    parser.add_argument("--reasoning-effort", default="none", help="'' to omit (Grok non-reasoning rejects it)")
    parser.add_argument("--job", nargs=3, action="append", required=True,
                        metavar=("PROMPTS", "OUT", "MAX_TOKENS"))
    parser.add_argument("--n", type=int, default=6, help="clean answers per question: the original + n-1")
    parser.add_argument("--m", type=int, default=5, help="salted answers per question")
    parser.add_argument("--key", type=int, default=42, help="only seeds the salts (as in run_vllm.py)")
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--limit", type=int, help="first N questions only (smoke test)")
    args = parser.parse_args()

    client = openai.AsyncOpenAI(api_key=api_key(args.env_file, args.key_name), base_url=args.base_url,
                                max_retries=2, timeout=60)
    sem = asyncio.Semaphore(args.concurrency)
    for prompts_path, out_path, max_tokens in args.job:
        if args.limit:
            lines = [l for l in open(prompts_path, encoding="utf-8") if l.strip()][:args.limit]
            tmp = Path(out_path).with_suffix(".prompts.tmp.jsonl")
            tmp.write_text("".join(lines), encoding="utf-8")
            await run_job(client, sem, args, tmp, out_path, int(max_tokens))
            tmp.unlink()
        else:
            await run_job(client, sem, args, prompts_path, out_path, int(max_tokens))


if __name__ == "__main__":
    asyncio.run(main())
