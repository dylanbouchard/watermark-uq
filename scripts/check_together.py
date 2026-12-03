"""Live checks of the Together backend (src/watermarking/together.py). Costs a few cents.

    export TOGETHER_API_KEY=...
    python scripts/check_together.py                      # all registered models
    python scripts/check_together.py --models zai-org/GLM-5.3-Flash --tokens 200

For every model it reports

  template   our raw prompt against Together's own chat endpoint with reasoning off: number of
             prompt tokens (ours has the tokens of `suffix` on top) and the greedy answers;
  stepwise   greedy decoding token by token through `next_token` against the API's own greedy
             continuation of the same raw prompt. Equal texts mean that re-sending the text
             after every token gives the model the tokens it would have had anyway. Texts
             that part where two candidates are nearly tied are the noise of the next line;
  noise      how much the reported distribution for one prompt differs between calls
             (largest total-variation distance over repeated, uncached calls);
  settings   whether the reported distribution depends on the sampling settings of the call.
             `next_token` always sends temperature 1 and top_p 1, so a dependence on the
             temperature is harmless; a dependence on anything else would not be;
  entropy    how much choice the model has per token. A watermark can only act where there
             is choice, so low entropy means low z;
  watermark  for each scheme: z with the right key, with a wrong key, and for unwatermarked
             text, and whether a second run with the same key gives the same text.
"""
import argparse
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from watermarking import KGW, DiPmark, Gumbel, SynthID  # noqa: E402
from watermarking.together import MODELS, TogetherLM, detect, generate  # noqa: E402

# How to switch reasoning off on the chat endpoint (only used for the template check).
CHAT_OFF = {"MiniMaxAI/MiniMax-M3.1-Flash": {"reasoning": {"enabled": False}}}
SHORT = [{"role": "user", "content": "Name the capital of France and one famous landmark there. Use two short lines."}]
LONG = [{"role": "user", "content": "Write a detailed encyclopedia-style biography of the novelist George Eliot."}]
SCHEMES = [KGW(), DiPmark(), Gumbel(), SynthID()]
KEY, WRONG_KEY = 42, 43


def greedy(lm, prompt, max_new_tokens):
    """Token-by-token greedy decoding through next_token."""
    text = ""
    for _ in range(max_new_tokens):
        token = lm.next_token(prompt + text)[0][0]
        if token in lm.stop:
            break
        text += token
    return text


def tv(a, b):
    """Total-variation distance between two candidate lists [(token, logp), ...]."""
    a, b = dict(a), dict(b)
    return 0.5 * sum(abs(math.exp(a.get(t, -99)) - math.exp(b.get(t, -99))) for t in set(a) | set(b))


def check(model, tokens):
    lm = TogetherLM(model)
    out = [f"== {model}"]
    short = lm.chat_prompt(SHORT)

    # template
    chat = lm.post("chat/completions", {"model": model, "messages": SHORT, "max_tokens": 60, "temperature": 0,
                                        **CHAT_OFF.get(model, {"reasoning_effort": "none"})})
    raw = lm.post("completions", {"model": model, "prompt": short, "max_tokens": 60, "temperature": 0})
    native = raw["choices"][0]["text"]
    out.append(f"  template   prompt tokens: ours {raw['usage']['prompt_tokens']}, chat endpoint "
               f"{chat['usage']['prompt_tokens']} (suffix {lm.suffix!r})")
    out.append(f"             chat endpoint answer: {chat['choices'][0]['message'].get('content')!r}")
    out.append(f"             our prompt, answer:   {native!r}")

    # stepwise
    stepwise = greedy(lm, short, 60)
    out.append(f"  stepwise   {'same text as the API continuation' if stepwise == native else 'DIFFERENT: ' + repr(stepwise)}")

    # noise: 8 fresh calls at each of three places in the answer
    worst = 0.0
    for prefix in ("", stepwise[: len(stepwise) // 2], stepwise):
        draws = [TogetherLM(model).next_token(short + prefix) for _ in range(8)]
        worst = max(worst, max(tv(a, b) for a in draws for b in draws))
    out.append(f"  noise      largest TV between calls: {worst:.4f}")

    # settings: which sampling settings of a call change the distribution it reports?
    def reported(**settings):
        reply = lm.post("completions", {"model": model, "prompt": short, "max_tokens": 1, "logprobs": 20,
                                        "ignore_eos": True, **settings})
        return list(reply["choices"][0]["logprobs"]["top_logprobs"][0].items())

    plain = [reported(temperature=1, top_p=1) for _ in range(4)]
    cold = min(tv(a, reported(temperature=0.3, top_p=1)) for a in plain)
    other = min(tv(a, reported(temperature=1, top_p=0.5, top_k=3, repetition_penalty=1.3)) for a in plain)
    out.append(f"  settings   TV to a call with temperature 0.3: {cold:.4f}; with top_p 0.5, top_k 3, "
               f"repetition_penalty 1.3: {other:.4f}")

    # watermark
    prompt = lm.chat_prompt(LONG)

    def run(scheme):
        gen = generate(lm, prompt, scheme, KEY, max_new_tokens=tokens, generator=torch.Generator().manual_seed(0))
        again = generate(lm, prompt, scheme, KEY, max_new_tokens=tokens, generator=torch.Generator().manual_seed(1))
        return gen, again

    with ThreadPoolExecutor(len(SCHEMES) + 1) as pool:
        runs = list(pool.map(run, [None] + SCHEMES))
    plain = runs[0][0]
    entropy = [-sum(math.exp(lp) * lp for lp in step.logp_clean) for step in plain.steps]
    sure = sum(step.logp_clean[0] > math.log(0.9) for step in plain.steps) / len(plain.steps)
    out.append(f"  entropy    of p per token of unwatermarked text: {sum(entropy) / len(entropy):.2f} nats; "
               f"{sure:.0%} of the tokens have a candidate above 90%")
    for scheme, (gen, again) in zip(SCHEMES, runs[1:]):
        right, wrong, clean = (detect(scheme, k, t) for k, t in ((KEY, gen.tokens), (WRONG_KEY, gen.tokens), (KEY, plain.tokens)))
        skipped = sum(not s.watermarked for s in gen.steps)
        out.append(f"  {type(scheme).__name__:<8}   z right key {right['z']:6.2f} (p={right['p']:.1e}, n={right['n']})   "
                   f"wrong key {wrong['z']:5.2f}   unwatermarked {clean['z']:5.2f}   "
                   f"same key twice: {'same text' if gen.text == again.text else 'different text'}   "
                   f"{len(gen.tokens)} tokens ({gen.finish_reason}), {skipped} steps unwatermarked")
    out.append(f"  sample     {runs[1][0].text[:160]!r}")
    out.append(f"  usage      {lm.calls} calls, {lm.prompt_tokens} prompt tokens")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--tokens", type=int, default=150, help="length of the watermarked answers")
    args = parser.parse_args()
    with ThreadPoolExecutor(len(args.models)) as pool:
        for report in pool.map(lambda m: check(m, args.tokens), args.models):
            print(report, flush=True)
