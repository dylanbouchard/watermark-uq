"""Top up the per-sentence salted samples (variant "persent") to m compliant replies per question and
condition, as Algorithm 1 does for echoed salts: keep the existing compliant samples, sample extra
attempts (sample index 5, 6, ...) under the same fixed key until m replies follow the format, up to
`--cap` attempts in all. Every new salt's final token differs from those of all earlier salts of the
same prompt, including discarded attempts (one used set per prompt, shared by all conditions; attempt
j of a prompt has the same salts under every condition, as in run_vllm.py).

    PYTHONPATH=src python scripts/topup_persent.py --model meta-llama/Llama-3.1-8B-Instruct \\
        --prompts data/factscore_100w.jsonl \\
        --answers results_persent/factscore_100w/meta-llama__Llama-3.1-8B-Instruct.jsonl.gz \\
        --out results_persent/factscore_100w/meta-llama__Llama-3.1-8B-Instruct.persent_topup.jsonl.gz

Compliance for counting is strip_salts(..., allow_preamble=True), as in claim_nli.py. Each round asks
for twice the missing number of attempts per cell (capped). Records are written like run_vllm.py's,
with "topup": true; claim_nli.py reads this file next to <model>.jsonl.gz and keeps, per cell, the
first m compliant persent samples in sample order.
"""
import argparse
import collections
import gzip
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_vllm  # noqa: E402
from watermarking.models import llm_kwargs  # noqa: E402
from watermarking.scorers import make_salt, salted_per_sentence, strip_salts  # noqa: E402
from watermarking.vllm_backend import WatermarkLogitsProcessor, record_from_output, sampling_params  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--answers", required=True, help="the run_vllm.py persent file to top up")
    ap.add_argument("--out", required=True)
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--cap", type=int, default=20, help="attempts per question and condition, existing ones included")
    ap.add_argument("--key", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    args = ap.parse_args()

    items = {it["id"]: it for it in (json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip())}
    ok = collections.Counter()           # (id, scheme) -> compliant samples so far
    attempts = collections.Counter()     # (id, scheme) -> attempts so far
    salts = collections.defaultdict(dict)  # id -> {sample: salt list}
    n_codes = groups = None
    dataset = None
    for line in gzip.open(args.answers, "rt"):
        r = json.loads(line)
        if r["variant"] != "persent":
            continue
        cell = (r["id"], r["scheme"])
        attempts[cell] += 1
        ok[cell] += strip_salts(r["text"], r["salt"], allow_preamble=True)[0] is not None
        salts[r["id"]][r["sample"]] = r["salt"]
        n_codes, groups, dataset = len(r["salt"]), len(r["salt"][0].split("-")), r["dataset"]
    schemes = sorted({s for _, s in attempts}, key=lambda s: (s is not None, s or ""))

    from vllm import LLM
    run_vllm.MODEL = args.model
    llm = LLM(args.model, logits_processors=[WatermarkLogitsProcessor], max_logprobs=args.top_k,
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
              **llm_kwargs(args.model))
    tok = llm.get_tokenizer()
    final_token = lambda s: tok.encode("\n" + s, add_special_tokens=False)[-1]  # noqa: E731, as run_vllm.py

    used = {i: {final_token(s) for lst in salts[i].values() for s in lst} for i in salts}
    rngs = {i: random.Random(f"{args.key}-{i}-persent-topup") for i in salts}

    def salt_list(i, j):
        """Salts of attempt j of prompt i, drawn in order of j, so every condition gets the same."""
        while j not in salts[i]:
            nxt = max(salts[i]) + 1
            salts[i][nxt] = [make_salt(rngs[i], groups=groups, used=used[i], final_token=final_token)
                             for _ in range(n_codes)]
        return salts[i][j]

    print(f"before: {sum(min(v, args.m) for v in ok.values())}/{args.m * len(attempts)} compliant samples; "
          f"{sum(v >= args.m for v in ok.values())}/{len(attempts)} cells complete", flush=True)
    tokens = args.max_tokens + 12 * n_codes  # as run_vllm.py
    with gzip.open(args.out, "wt", encoding="utf-8") as out:
        rnd = 0
        while True:
            reqs = []
            for (i, scheme), n in sorted(attempts.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
                need = args.m - ok[(i, scheme)]
                if need <= 0 or n >= args.cap:
                    continue
                for j in range(n, min(n + 2 * need, args.cap)):
                    reqs.append((i, scheme, j))
            if not reqs:
                break
            rnd += 1
            prompts, params = [], []
            for i, scheme, j in reqs:
                item = run_vllm._salted_item(items[i], salt_list(i, j), salted_per_sentence)
                prompts.append(run_vllm.chat_prompts(tok, [item])[0])
                params.append(sampling_params(scheme, key=args.key, temperature=args.temperature,
                                              top_k=args.top_k, max_tokens=tokens, detokenize=False))
            outputs = llm.generate(prompts, params)
            got = 0
            for (i, scheme, j), output in zip(reqs, outputs):
                record = record_from_output(output, top_k=args.top_k)
                record["text"] = tok.decode(record["token_ids"], skip_special_tokens=True)
                salt = salt_list(i, j)
                record["answer_text"], record["salts_echoed"] = strip_salts(record["text"], salt)
                good = strip_salts(record["text"], salt, allow_preamble=True)[0] is not None
                attempts[(i, scheme)] += 1
                ok[(i, scheme)] += good
                got += good
                out.write(json.dumps({"id": i, "variant": "persent", "sample": j, "scheme": scheme,
                                      "key": args.key, "salt": salt, "max_tokens": tokens, "topup": True,
                                      "model": args.model, "dataset": dataset, "temperature": args.temperature,
                                      "top_k": args.top_k, **record}) + "\n")
            print(f"round {rnd}: {len(reqs)} attempts, {got} compliant; "
                  f"{sum(v >= args.m for v in ok.values())}/{len(attempts)} cells complete", flush=True)
    for scheme in schemes:
        cells = [c for c in attempts if c[1] == scheme]
        print(f"{scheme}: complete {sum(ok[c] >= args.m for c in cells)}/{len(cells)}, "
              f"mean attempts {sum(attempts[c] for c in cells) / len(cells):.1f}, "
              f"compliant samples kept {sum(min(ok[c], args.m) for c in cells)}/{args.m * len(cells)}", flush=True)
    print("topup done", flush=True)


if __name__ == "__main__":
    main()
