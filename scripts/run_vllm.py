"""Watermarked generation with vLLM on a GPU machine; writes one JSON line per answer.

    pip install vllm==0.34.0            # the processor is written for this version's interface
    PYTHONPATH=src python scripts/run_vllm.py --model meta-llama/Llama-3.1-8B-Instruct --n 6 \\
        --job data/nq_open_1000.jsonl results/nq_open/llama.jsonl.gz 64 \\
        --job data/math_1000.jsonl results/math/llama.jsonl.gz 1024

Each --job is PROMPTS OUT MAX_TOKENS; the model loads once for all jobs. An OUT ending in .gz
is written compressed. Per question and condition (no watermark and each scheme):
    variant "fixed":  the original response (sample 0) and 5 more, all under one key;
    variant "fresh":  5 responses, each under its own key (key-refreshed sampling);
    variant "salted": 5 responses under the fixed key, each told to start with its own random
                      code (echoed-salt sampling); "answer_text" is the reply without it.
Each line stores token ids and, per answer token, the top-50 candidate ids with the model's raw
log-probabilities; watermarking.vllm_backend.load_row rebuilds p, q and the Generation.

The five models chosen for the study (one per developer):
    meta-llama/Llama-3.1-8B-Instruct     (gated: request access on the Hub first)
    Qwen/Qwen3-8B
    google/gemma-4-12B-it                (~24 GB; on a 24 GB GPU use google/gemma-4-E4B-it)
    mistralai/Mistral-7B-Instruct-v0.3
    microsoft/Phi-4-mini-instruct

prompts.jsonl: one {"id": ..., "messages": [{"role": "user", "content": ...}]} per line.

Every answer is written with its watermark settings, so all scorers in scorers.py can run
later without the model.

Reasoning ("thinking") is switched off unless --thinking is given.

--check runs a short self-test first: every scheme on two prompts, with the detector's z for
the right key, a wrong key and no watermark, and whether Gumbel with one key repeats itself.
"""
import argparse
import gzip
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from watermarking.models import chat_prompt, llm_kwargs  # noqa: E402
from watermarking.scorers import (make_salt, salted, salted_per_sentence, strip_salt,  # noqa: E402
                                  strip_salts)
from watermarking.vllm_backend import (WatermarkLogitsProcessor, make_scheme,  # noqa: E402
                                       record_from_output, sampling_params, to_generation)


MODEL = None  # set in main(); chat_prompts applies its settings (watermarking/models.py)


def chat_prompts(tokenizer, items, thinking=False):
    """The chat template applied to each item's messages, with the reasoning phase off unless
    thinking=True (see watermarking.models.chat_text)."""
    return [chat_prompt(tokenizer, item["messages"], MODEL, thinking) for item in items]


FINAL_TOKEN = None  # set in main(): the tokenizer's last token id of a salt (make_salt's distinctness check)


def _salted_item(item, salt, wrap=salted):
    """The item with its last user message asking the model to echo `salt` first (or, with
    wrap=salted_per_sentence, the list `salt` before its sentences)."""
    messages = [dict(m) for m in item["messages"]]
    messages[-1]["content"] = wrap(messages[-1]["content"], salt)
    return {**item, "messages": messages}


def requests_for(item, args):
    """(variant, sample, key, salt) of every answer to one question under one condition.
    fixed:  the original response (sample 0) and n-1 more, all under the key --key;
    fresh:  m responses, each under its own key (key-refreshed sampling);
    salted: m responses under --key, each starting with its own echoed salt;
    persent: m responses under --key, each sentence preceded by its own echoed salt (a list of
             --persent-codes salts of --persent-groups groups per response, all final tokens of
             one prompt's salts pairwise distinct under the model's tokenizer)."""
    out = []
    if "fixed" in args.variants:
        out += [("fixed", i, args.key, None) for i in range(args.n)]
    if "fresh" in args.variants:
        out += [("fresh", i, args.key + 1 + i, None) for i in range(args.m)]
    if "salted" in args.variants:
        rng = random.Random(f"{args.key}-{item.get('id')}")
        used = set()  # final tokens of this prompt's salts, kept pairwise distinct (Algorithm 1)
        out += [("salted", i, args.key, make_salt(rng, used=used)) for i in range(args.m)]
    if "persent" in args.variants:
        rng = random.Random(f"{args.key}-{item.get('id')}-persent")
        used = set()
        out += [("persent", i, args.key,
                 [make_salt(rng, groups=args.persent_groups, used=used, final_token=FINAL_TOKEN)
                  for _ in range(args.persent_codes)]) for i in range(args.m)]
    return out


def run_job(llm, tokenizer, args, prompts_path, out_path, max_tokens):
    items = [json.loads(line) for line in open(prompts_path, encoding="utf-8") if line.strip()]
    dataset = Path(prompts_path).stem
    plain = chat_prompts(tokenizer, items, args.thinking)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if str(out_path).removesuffix(".part").endswith(".gz") else open
    with opener(out_path, "wt", encoding="utf-8") as out:
        for name in args.schemes:
            scheme = None if name == "none" else name
            prompts, params, settings = [], [], []
            for item, prompt in zip(items, plain):
                for variant, i, key, salt in requests_for(item, args):
                    if variant == "persent":
                        prompt_i = chat_prompts(tokenizer, [_salted_item(item, salt, salted_per_sentence)],
                                                args.thinking)[0]
                        tokens = max_tokens + 12 * len(salt)  # room for the echoed salts
                    elif salt is not None:
                        prompt_i = chat_prompts(tokenizer, [_salted_item(item, salt)], args.thinking)[0]
                        tokens = max_tokens + 32  # room for the echoed salt
                    else:
                        prompt_i, tokens = prompt, max_tokens
                    prompts.append(prompt_i)
                    # detokenize=False: vLLM would otherwise turn all 50 candidates of every token into
                    # text in one CPU thread, which starves the GPU; the answer text is decoded below.
                    params.append(sampling_params(scheme, key=key, temperature=args.temperature,
                                                  top_k=args.top_k, max_tokens=tokens, detokenize=False))
                    settings.append({"id": item.get("id"), "variant": variant, "sample": i, "scheme": scheme,
                                     "key": key, "salt": salt, "max_tokens": tokens})
            outputs = llm.generate(prompts, params)
            for setting, output in zip(settings, outputs):
                record = record_from_output(output, top_k=args.top_k)
                record["text"] = tokenizer.decode(record["token_ids"], skip_special_tokens=True)
                if setting["variant"] == "persent":
                    record["answer_text"], record["salts_echoed"] = strip_salts(record["text"], setting["salt"])
                elif setting["salt"] is not None:
                    record["answer_text"] = strip_salt(record["text"], setting["salt"])  # None: salt not echoed
                out.write(json.dumps({**setting, "model": args.model, "dataset": dataset,
                                      "temperature": args.temperature, "top_k": args.top_k, **record}) + "\n")
            print(f"{dataset} {name}: {len(outputs)} answers written", flush=True)


def check(llm, tokenizer, args):
    items = [{"messages": [{"role": "user", "content": "Write a detailed biography of the novelist George Eliot."}]},
             {"messages": [{"role": "user", "content": "Explain how vaccines train the immune system."}]}]
    prompts = chat_prompts(tokenizer, items, args.thinking)
    plain = [to_generation(o, None) for o in llm.generate(prompts, sampling_params(None, max_tokens=200, top_k=args.top_k))]
    for name in [s for s in args.schemes if s != "none"]:
        scheme = make_scheme(name)
        params = sampling_params(name, key=42, max_tokens=200, top_k=args.top_k)
        gens = [to_generation(o, name, key=42, top_k=args.top_k) for o in llm.generate(prompts, params)]
        again = [to_generation(o, name, key=42, top_k=args.top_k) for o in llm.generate(prompts, params)]
        for i, gen in enumerate(gens):
            print(f"{name:8} prompt {i}: z right key {gen.detect(scheme, 42)['z']:6.2f}   wrong key "
                  f"{gen.detect(scheme, 43)['z']:5.2f}   no watermark {plain[i].detect(scheme, 42)['z']:5.2f}   "
                  f"same key twice: {'same' if gen.ids == again[i].ids else 'different'}   {len(gen.ids)} tokens")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts")
    parser.add_argument("--out")
    parser.add_argument("--job", nargs=3, action="append", default=[], metavar=("PROMPTS", "OUT", "MAX_TOKENS"),
                        help="one dataset: prompts file, output file, max new tokens (repeatable)")
    parser.add_argument("--schemes", nargs="+", default=["none", "KGW", "DiPmark", "Gumbel", "SynthID"])
    parser.add_argument("--n", type=int, default=6, help="fixed-key answers per question: the original + n-1")
    parser.add_argument("--m", type=int, default=5, help="fresh-key and salted answers per question")
    parser.add_argument("--variants", nargs="+", default=["fixed", "fresh", "salted"],
                        choices=["fixed", "fresh", "salted", "persent"])
    parser.add_argument("--persent-codes", type=int, default=7, help="salts offered per persent response")
    parser.add_argument("--persent-groups", type=int, default=2,
                        help="4-character groups per persent salt (at least the largest context width in tokens)")
    parser.add_argument("--key", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--thinking", action="store_true", help="keep the model's reasoning phase on")
    parser.add_argument("--max-model-len", type=int, default=8192)
    args = parser.parse_args()

    from vllm import LLM

    global MODEL
    MODEL = args.model
    llm = LLM(args.model, logits_processors=[WatermarkLogitsProcessor], max_logprobs=args.top_k,
              max_model_len=args.max_model_len, **llm_kwargs(args.model))
    tokenizer = llm.get_tokenizer()
    global FINAL_TOKEN
    FINAL_TOKEN = lambda s: tokenizer.encode("\n" + s, add_special_tokens=False)[-1]  # noqa: E731
    if args.check:
        check(llm, tokenizer, args)
    jobs = [(p, o, int(m)) for p, o, m in args.job]
    if args.prompts:
        jobs.append((args.prompts, args.out, args.max_tokens))
    for prompts_path, out_path, max_tokens in jobs:
        run_job(llm, tokenizer, args, prompts_path, out_path, max_tokens)


if __name__ == "__main__":
    main()
