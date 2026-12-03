"""Teacher-forced pass: what the scorers need from a full forward pass over each stored answer.

    PYTHONPATH=src python scripts/run_teacher_forced.py --model Qwen/Qwen3-8B \\
        --answers results/triviaqa/Qwen__Qwen3-8B.jsonl.gz --out results/triviaqa/Qwen__Qwen3-8B.tf

The answer pass keeps the top 50 candidates per token. Some scorers need the whole next-token
distribution, or the probabilities without the question. This pass feeds
the exact stored token ids (prompt + answer) through the model with Hugging Face Transformers
and writes, for every original response (variant "fixed", sample 0; --all for every answer):

  <out>.jsonl.gz, one line per answer, per answer token:
    entropy            Shannon entropy of the full next-token distribution p (nats)   token entropy, CPMI
    renyi_t2           LM-Polygraph RenyiNeg statistic: Renyi divergence of order 0.5   Renyi divergence
                       from uniform, of softmax(logits / 2)
    fisher_rao_t2      LM-Polygraph FisherRao statistic: (2/pi) arccos(sum sqrt(p_v/V))  Fisher-Rao
                       of softmax(logits / 2)
    renyi, fisher_rao  the same two at temperature 1 (fisher_rao without the 2/pi)
    logp               log p of the realised token (check against the answer pass)
    logp_uncond        log p of the realised token given only the start token and the   PMI, conditional PMI
                       answer before it (LM-Polygraph's p(y_t | y_<t) for a base model)
    logp_uncond_chat   the same after a chat turn with an empty user message
All of it is computed under the clean model p, as the provider sees it; the watermarked view q
comes from the answer pass itself.

Renyi divergence of order a from uniform u over V tokens: log(sum_v p_v^a * V^(a-1)) / (a-1).
Fisher-Rao distance to uniform: 2 * arccos(sum_v sqrt(p_v / V)). LM-Polygraph (estimators/
renyi_neg.py, fisher_rao.py, read 17 Nov 2026) uses a = 0.5 and temperature 2, and scales
Fisher-Rao by 1/pi; its scores are the negated means of these per-token values.
"""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ALPHA = 0.5


def load_model(name, device):
    import transformers

    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    except ValueError as e:  # multimodal checkpoints (Gemma 4) register under image-text-to-text
        if "Unrecognized configuration class" not in str(e):
            raise
        model = transformers.AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16)
    return model.to(device).eval(), transformers.AutoTokenizer.from_pretrained(name)


def renyi_fisher_rao(logits, temperature=1.0):
    """Per-row Renyi divergence (order ALPHA) from uniform and Fisher-Rao distance to uniform
    (2 * arccos of the Bhattacharyya coefficient) of softmax(logits / temperature)."""
    logp = torch.log_softmax(logits.float() / temperature, dim=-1)
    vocab = logits.shape[-1]
    renyi = (torch.logsumexp(ALPHA * logp, dim=-1) + (ALPHA - 1) * math.log(vocab)) / (ALPHA - 1)
    bc = (torch.exp(0.5 * logp).sum(-1) / math.sqrt(vocab)).clamp(max=1.0)
    return renyi, 2 * torch.arccos(bc)


def distribution_stats(logits):
    """Per-row entropy, Renyi divergence from uniform and Fisher-Rao distance to uniform at
    temperature 1, and the log-probabilities, from logits (n, V), in float32."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    entropy = -(logp.exp() * logp).sum(-1)
    renyi, fisher_rao = renyi_fisher_rao(logits)
    return entropy, renyi, fisher_rao, logp


KEYS = ("entropy", "renyi", "fisher_rao", "renyi_t2", "fisher_rao_t2", "logp", "logp_uncond", "logp_uncond_chat")


@torch.no_grad()
def forward(model, sequences, device):
    """Logits for a batch of id lists (right-padded)."""
    width = max(len(s) for s in sequences)
    ids = torch.zeros(len(sequences), width, dtype=torch.long)
    mask = torch.zeros(len(sequences), width, dtype=torch.long)
    for i, s in enumerate(sequences):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--answers", required=True)
    parser.add_argument("--out", required=True, help="output prefix: writes <out>.jsonl.gz")
    parser.add_argument("--all", action="store_true", help="every answer, not only the original responses")
    parser.add_argument("--batch-tokens", type=int, default=4096,
                        help="tokens per forward pass (the logits alone take batch-tokens x vocabulary x 2 bytes)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    rows = []
    with gzip.open(args.answers, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if args.all or (row.get("variant", "fixed") == "fixed" and row["sample"] == 0):
                rows.append({k: row[k] for k in ("id", "scheme", "key", "variant", "sample", "prompt_ids", "token_ids")})
    model, tokenizer = load_model(args.model, args.device)
    from watermarking.models import chat_text
    uncond_text = chat_text(tokenizer, [{"role": "user", "content": ""}], args.model)
    uncond_chat = tokenizer(uncond_text, add_special_tokens=False)["input_ids"]  # template already has BOS
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []

    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt_ids"]) + len(rows[i]["token_ids"]))
    results = [None] * len(rows)
    start = 0
    while start < len(order):
        width = len(rows[order[start]]["prompt_ids"]) + len(rows[order[start]]["token_ids"])
        stop = start + 1
        while stop < len(order):
            width = max(width, len(rows[order[stop]]["prompt_ids"]) + len(rows[order[stop]]["token_ids"]))
            if width * (stop - start + 1) > args.batch_tokens:
                break
            stop += 1
        batch = [rows[i] for i in order[start:stop]]
        logits = forward(model, [r["prompt_ids"] + r["token_ids"] for r in batch], args.device)
        # Unconditional pass: the answer after only `prefix`. With an empty prefix (a tokenizer
        # without a start token) the first answer token has no context and gets NaN; LM-Polygraph
        # leaves the first token out of PMI as well.
        uncond = {name: (forward(model, [prefix + r["token_ids"] for r in batch], args.device), len(prefix))
                  for name, prefix in (("logp_uncond", bos), ("logp_uncond_chat", uncond_chat))}
        for b, (i, r) in enumerate(zip(order[start:stop], batch)):
            n, p_len = len(r["token_ids"]), len(r["prompt_ids"])
            if n == 0:
                results[i] = {k: [] for k in KEYS}
                continue
            tok = torch.tensor(r["token_ids"], device=logits.device)
            step_logits = logits[b, p_len - 1:p_len - 1 + n]
            entropy, renyi, fr, logp = distribution_stats(step_logits)
            renyi_t2, fr_t2 = renyi_fisher_rao(step_logits, temperature=2.0)
            res = {"entropy": entropy.tolist(), "renyi": renyi.tolist(), "fisher_rao": fr.tolist(),
                   "renyi_t2": renyi_t2.tolist(), "fisher_rao_t2": (fr_t2 / math.pi).tolist(),
                   "logp": logp.gather(1, tok[:, None])[:, 0].tolist()}
            for name, (u_logits, u_len) in uncond.items():
                values = []
                for j, t in enumerate(r["token_ids"]):
                    pos = u_len + j - 1  # the position whose logits predict answer token j
                    values.append(math.nan if pos < 0 else torch.log_softmax(u_logits[b, pos].float(), -1)[t].item())
                res[name] = values
            results[i] = res
        start = stop
        print(f"{start}/{len(rows)} answers", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(f"{args.out}.jsonl.gz", "wt", encoding="utf-8") as out:
        for r, res in zip(rows, results):
            out.write(json.dumps({k: r[k] for k in ("id", "scheme", "key", "variant", "sample")} | res) + "\n")
    print(f"wrote {len(rows)} answers to {args.out}.jsonl.gz", flush=True)


if __name__ == "__main__":
    main()
