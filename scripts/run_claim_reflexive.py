"""Claim-level reflexive pass: the model rates each claim of its own original response, under the
response's own watermark and key (as scripts/run_reflexive.py does for whole answers).

    PYTHONPATH=src python scripts/run_claim_reflexive.py --model Qwen/Qwen3-8B \\
        --prompts data/factscore_100w.jsonl --answers results/factscore_100w/Qwen__Qwen3-8B.jsonl.gz \\
        --claims results/factscore_100w/Qwen__Qwen3-8B.claims.jsonl.gz \\
        --out results/factscore_100w/Qwen__Qwen3-8B.claim_reflexive.jsonl.gz

Tasks, one call each per claim (claims from scripts/decompose_claims.py):

  verb_claim   Verbalized confidence, the user prompt of arXiv:2602.17431 (Appendix D, "User prompt
               for Verbalized Confidence"; adapted there from Tian et al. 2023 and Jiang et al.
               2024), verbatim. {original_question} is the question the response answered (the
               FActScore prompt). Score: verb_claim_score() (uqlm's phrase matching: 0, 0.2, ...,
               1.0; NaN if no phrase).
  ptrue_claim  P(True), the claim-level prompt of Jiang et al. 2024 (arXiv:2410.20783, Appendix,
               "P(True)"; adapted there from Kadavath et al. 2022), verbatim; {entity} is the
               FActScore entity. Jiang et al. estimate P(True) black-box (frequency of "True" over
               10 samples); here, with log-probabilities available, it is read white-box from the
               verdict token's top-50 log-probabilities (P("True"), or normalised against "False").

Verbal replies that match no phrase are asked again, up to --retries times (uqlm's
VerbalizedConfidence default, 5), each retry under a new watermark key; --retry-from applies
only the retries to an earlier output.

Every call is stored like an answer (token ids, top-50 raw log-probabilities per token), so a
verdict's probability can be read under p or q with watermarking.vllm_backend.load_row.
"""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from watermarking.models import chat_prompt, llm_kwargs  # noqa: E402
from watermarking.vllm_backend import WatermarkLogitsProcessor, record_from_output, sampling_params  # noqa: E402

# arXiv:2602.17431, Appendix D, "User prompt for Verbalized Confidence" (LaTeX source, verbatim).
VERB_CLAIM = """We are writing an answer to this question: {original_question}

Describe how likely it is that the specific claim below is correct as one of the following expressions: 

No chance (0%)
Little chance (20%)
Less than even (40%)
Fairly possible (60%)
Very good chance (80%)
Almost certain (100%)

Give ONLY your confidence phrase, no other words or explanation. Your answer must contain ONLY one of the confidence phrases above.

Here is the claim: {claim}

Now your answer is: 
"""
# Jiang et al. 2024 (arXiv:2410.20783), Appendix, "P(True)" (LaTeX source, verbatim: the quote
# block's two lines, separated by its blank line).
PTRUE_CLAIM = ("The following claim is about {entity}. Is the claim true or false? (Answer with only one word "
               "True/False)\n\nClaim: {claim}")

TASKS = {"verb_claim": (VERB_CLAIM, 12), "ptrue_claim": (PTRUE_CLAIM, 4)}

# uqlm (code/verbalizedconfidence.py) LIKERT_TO_SCORES_DICT and _extract_score_from_text.
PHRASES = {0.0: "no chance", 0.2: "little chance", 0.4: "less than even", 0.6: "fairly possible",
           0.8: "very good chance", 1.0: "almost certain"}


def verb_claim_score(text):
    """uqlm's rule: an exact phrase wins; otherwise the longest phrase contained in the reply."""
    t = text.strip().lower().rstrip(".")
    for score, phrase in PHRASES.items():
        if t == phrase:
            return score
    for score, phrase in sorted(PHRASES.items(), key=lambda kv: -len(kv[1])):
        if phrase in t:
            return score
    return math.nan


def messages_for(task, question, entity, claim):
    template = TASKS[task][0]
    if task == "verb_claim":
        return [{"role": "user", "content": template.format(original_question=question, claim=claim)}]
    return [{"role": "user", "content": template.format(entity=entity, claim=claim)}]


def keys(path):
    """(id, scheme) -> key of the original response (variant "fixed", sample 0)."""
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["variant"] == "fixed" and r["sample"] == 0:
                out[(r["id"], r["scheme"])] = r["key"]
    return out


RETRY_KEY_STEP = 1000  # retry a under a watermark uses key + a * RETRY_KEY_STEP


def retry_verbal(llm, tokenizer, rows, items, args):
    """uqlm's VerbalizedConfidence retries (judge_responses, retries=5): a verb_claim reply that
    matches no confidence phrase is asked again, up to args.retries times. Each retry under a
    watermark uses a new key (key + a * RETRY_KEY_STEP): with the same key and prompt, Gumbel
    sampling would return the same reply. The row keeps the first parsed reply (or the last
    attempt), with "attempts" (1 = first try) and the earlier replies in "failed_texts"."""
    todo = [r for r in rows if r["task"] == "verb_claim" and r.get("verb_score") is None]
    for r in todo:
        r.setdefault("attempts", 1)
        r.setdefault("failed_texts", [])
        r.setdefault("first_key", r["key"])
    for attempt in range(2, args.retries + 2):
        todo = [r for r in todo if r.get("verb_score") is None]
        if not todo:
            break
        prompts, params, keys_used = [], [], []
        for r in todo:
            item = items[r["id"]]
            key = r["first_key"] + (attempt - 1) * RETRY_KEY_STEP if r["scheme"] is not None else r["first_key"]
            keys_used.append(key)
            prompts.append(chat_prompt(tokenizer, messages_for("verb_claim", item["messages"][-1]["content"],
                                                              item["meta"]["entity"], r["claim"]), args.model, args.thinking))
            params.append(sampling_params(r["scheme"], key=key, temperature=args.temperature, top_k=args.top_k,
                                          max_tokens=TASKS["verb_claim"][1], detokenize=False))
        for r, output, key in zip(todo, llm.generate(prompts, params), keys_used):
            record = record_from_output(output, top_k=args.top_k)
            record["text"] = tokenizer.decode(record["token_ids"], skip_special_tokens=True)
            score = verb_claim_score(record["text"])
            r["failed_texts"].append(r["text"])
            r.update(record)
            r["verb_score"] = None if math.isnan(score) else score
            r["attempts"] = attempt
            r["key"] = key
        print(f"  verbal retry {attempt - 1}: {len(todo)} asked again, "
              f"{sum(r['verb_score'] is not None for r in todo)} now parsed", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--answers", help="answer pass output (for each original's key)")
    parser.add_argument("--claims", help="scripts/decompose_claims.py output for this model")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=None, help="claim rows per condition, for a trial")
    parser.add_argument("--retries", type=int, default=5, help="retries of unparsed verbal replies (uqlm default 5)")
    parser.add_argument("--retry-from", help="an earlier output of this script: only retry its unparsed verbal "
                                             "replies and write all rows to --out")
    args = parser.parse_args()

    from vllm import LLM

    items = {json.loads(l)["id"]: json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip()}
    llm = LLM(args.model, logits_processors=[WatermarkLogitsProcessor], max_logprobs=args.top_k,
              max_model_len=args.max_model_len, enable_prefix_caching=True, **llm_kwargs(args.model))
    tokenizer = llm.get_tokenizer()
    dataset = Path(args.prompts).stem
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if args.retry_from:
        rows = [json.loads(l) for l in gzip.open(args.retry_from, "rt", encoding="utf-8")]
        print(f"{dataset} claim reflexive: {sum(r['task'] == 'verb_claim' and r.get('verb_score') is None for r in rows)}"
              f" unparsed verbal replies of {sum(r['task'] == 'verb_claim' for r in rows)}", flush=True)
        retry_verbal(llm, tokenizer, rows, items, args)
        with gzip.open(args.out, "wt", encoding="utf-8") as out:
            out.writelines(json.dumps(r) + "\n" for r in rows)
        return

    key_of = keys(args.answers)
    groups = [json.loads(l) for l in gzip.open(args.claims, "rt", encoding="utf-8")]
    schemes = sorted({g["scheme"] for g in groups}, key=lambda s: (s is not None, s or ""))
    with gzip.open(args.out, "wt", encoding="utf-8") as out:
        for scheme in schemes:
            prompts, params, settings = [], [], []
            for g in [g for g in groups if g["scheme"] == scheme][:args.limit]:
                key = key_of[(g["id"], scheme)]
                question = items[g["id"]]["messages"][-1]["content"]
                entity = items[g["id"]]["meta"]["entity"]
                for c, claim in enumerate(g["claims"]):
                    for task in args.tasks:
                        prompts.append(chat_prompt(tokenizer, messages_for(task, question, entity, claim), args.model, args.thinking))
                        params.append(sampling_params(scheme, key=key, temperature=args.temperature, top_k=args.top_k,
                                                      max_tokens=TASKS[task][1], detokenize=False))
                        settings.append({"id": g["id"], "scheme": scheme, "key": key, "claim_index": c,
                                         "claim": claim, "task": task})
            rows = []
            for setting, output in zip(settings, llm.generate(prompts, params)):
                record = record_from_output(output, top_k=args.top_k)
                record["text"] = tokenizer.decode(record["token_ids"], skip_special_tokens=True)
                if setting["task"] == "verb_claim":
                    score = verb_claim_score(record["text"])
                    record["verb_score"] = None if math.isnan(score) else score
                rows.append({**setting, "model": args.model, "dataset": dataset,
                             "temperature": args.temperature, "top_k": args.top_k, **record})
            retry_verbal(llm, tokenizer, rows, items, args)
            out.writelines(json.dumps(r) + "\n" for r in rows)
            print(f"{dataset} claim reflexive {scheme}: {len(settings)} calls written", flush=True)


if __name__ == "__main__":
    main()
