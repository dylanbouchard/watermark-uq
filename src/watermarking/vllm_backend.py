"""The four watermarks inside vLLM (written for vLLM 0.34, Model Runner V2).

`WatermarkLogitsProcessor` is a vLLM custom logits processor. It does exactly what
processor.py does for Hugging Face, for every request that asks for it:

    temperature -> keep the top_k tokens -> watermark (reweight) -> vLLM draws the token

vLLM calls custom processors after its own bias, penalty and bad-words stages and before its
temperature, min_p and top-k/top-p (vllm/v1/worker/gpu/sample/sampler.py). Those vLLM
settings must therefore be neutral (temperature 1, no top-k, top-p 1, min_p 0, no penalties);
`sampling_params` sets them, and the processor refuses requests that change them.

The watermark is chosen per request, through SamplingParams.extra_args, so one engine serves
watermarked and unwatermarked requests and any mix of keys:

    from vllm import LLM
    from watermarking.vllm_backend import WatermarkLogitsProcessor, sampling_params, to_generation

    llm = LLM(model, logits_processors=[WatermarkLogitsProcessor], max_logprobs=50)
    params = sampling_params("SynthID", key=42, max_tokens=200)
    outputs = llm.generate(prompts, params)
    gens = [to_generation(o, "SynthID", key=42) for o in outputs]  # p and q of every token

With `vllm serve`: `--logits_processors watermarking.vllm_backend:WatermarkLogitsProcessor
--max-logprobs 50`, and in each request `"vllm_xargs": {"watermark": {...}}` together with
the neutral settings and `"logprobs": 50` (see `sampling_kwargs`).

Recording p and q: vLLM returns log-probabilities from before any processor (the default
logprobs mode, "raw_logprobs"). With logprobs=top_k these are the top_k candidates, from which
`to_generation` rebuilds p (temperature, renormalised) and then q, with the same function the
processor uses (`mark`). The raw values themselves are kept too (Step.logp_raw): the model's
top_k log-probabilities over the whole vocabulary, as an API would report them.

Not supported: speculative decoding (a request then has several logits rows per step).
"""
import json
import math
from types import SimpleNamespace
from functools import lru_cache

import torch

from . import hashing
from .records import Generation, Step
from .schemes import KGW, DiPmark, Gumbel, GumbelSoft, SynthID

try:
    from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor as _Base
except ImportError:  # vLLM is not installed (tests, CPU-only machines)
    _Base = object

SCHEMES = {"KGW": KGW, "DiPmark": DiPmark, "Gumbel": Gumbel, "GumbelSoft": GumbelSoft, "SynthID": SynthID}
EXTRA_ARG = "watermark"


@lru_cache(maxsize=None)
def _scheme(name, params_json):
    return None if name is None else SCHEMES[name](**json.loads(params_json))


def make_scheme(name, params=None):
    """KGW, DiPmark, Gumbel, GumbelSoft or SynthID with `params` (for example {"delta": 2.0}); None for no
    watermark."""
    if name is not None and name not in SCHEMES:
        raise ValueError(f"unknown watermark {name!r}; choose from {sorted(SCHEMES)} or None")
    return _scheme(name, json.dumps(params or {}, sort_keys=True))


def watermark_args(scheme=None, key=0, temperature=1.0, top_k=50, params=None):
    """The extra_args entry that turns the processor on for one request. scheme=None runs the
    unwatermarked baseline through exactly the same path (temperature and top-k by us)."""
    if not 0 <= int(key) < 2**32:
        raise ValueError("key must be an int in [0, 2**32)")
    if not temperature > 0:
        raise ValueError("temperature must be > 0 (greedy decoding cannot carry these watermarks)")
    make_scheme(scheme, params)  # fail early on a bad name or parameters
    return {EXTRA_ARG: {"scheme": scheme, "params": params or {}, "key": int(key),
                        "temperature": float(temperature), "top_k": int(top_k)}}


def sampling_kwargs(scheme=None, key=0, temperature=1.0, top_k=50, params=None, **kwargs):
    """Keyword arguments for vllm.SamplingParams: the watermark in extra_args, vLLM's own
    sampling settings neutral, and logprobs=top_k so that `to_generation` can rebuild p and q.
    Extra kwargs (max_tokens, seed, n, stop, ...) are passed through."""
    return {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0,
            "presence_penalty": 0.0, "frequency_penalty": 0.0, "logprobs": top_k,
            "extra_args": watermark_args(scheme, key, temperature, top_k, params), **kwargs}


def sampling_params(scheme=None, key=0, temperature=1.0, top_k=50, params=None, **kwargs):
    """vllm.SamplingParams for one watermark configuration (see `sampling_kwargs`)."""
    from vllm import SamplingParams

    return SamplingParams(**sampling_kwargs(scheme, key, temperature, top_k, params, **kwargs))


def _config(sampling_params):
    args = (getattr(sampling_params, "extra_args", None) or {}).get(EXTRA_ARG)
    if args is None:
        return None
    scheme = make_scheme(args.get("scheme"), args.get("params"))
    return scheme, int(args.get("key", 0)), float(args.get("temperature", 1.0)), int(args.get("top_k", 50))


# --- the watermark step, shared by the processor and `to_generation` -----------------------------


def contexts(history, lengths, h):
    """The last h tokens before each row's next token: history (B, T) token ids, lengths (B,)
    how many of them are valid. Rows with fewer than h tokens get None (handled one by one)."""
    idx = lengths[:, None] - h + torch.arange(h, device=history.device)
    return history.gather(1, idx.clamp(min=0))


def repeated_contexts(history, lengths, prompt_lens, h):
    """True for each row whose current context (its last h tokens) was already the context of
    an earlier generated token. Same rule as processor.repeated_context, per row."""
    width = history.shape[1]
    if width < h + 1:
        return torch.zeros(len(history), dtype=torch.bool, device=history.device)
    windows = history.unfold(1, h, 1)                   # (B, width-h+1, h); window s = tokens s..s+h-1
    current = contexts(history, lengths, h)             # (B, h)
    start = torch.arange(windows.shape[1], device=history.device)[None, :]
    # Contexts of the tokens generated so far: windows ending at prompt_len-1 .. length-2.
    valid = (start >= (prompt_lens[:, None] - h).clamp(min=0)) & (start <= lengths[:, None] - h - 1)
    return ((windows == current[:, None, :]).all(-1) & valid).any(-1) & (lengths >= h)


def mark(logits, history, lengths, prompt_lens, keys, scheme, temperature, top_k):
    """One watermark step for a batch of rows.

    logits: (B, V) model logits (or log-probabilities); history: (B, T) token ids of the text
    so far, valid up to `lengths` (B,); prompt_lens (B,); keys (B,) int64. Returns
    (logp_clean, logp_wm, ids, watermarked): (B, top_k) each, plus (B,) bool. logp_clean is
    the model after temperature and top-k; logp_wm what the token is drawn from."""
    logp = torch.log_softmax(logits.float() / temperature, dim=-1)
    logp, ids = logp.topk(min(top_k, logp.shape[-1]))
    logp = torch.log_softmax(logp, dim=-1)
    if scheme is None:
        return logp, logp, ids, torch.zeros(len(logp), dtype=torch.bool, device=logp.device)
    h = scheme.context_width
    history, lengths, prompt_lens = history.long(), lengths.long(), prompt_lens.long()
    seeds = hashing.window_seed(keys, contexts(history, lengths, h))
    for i in (lengths < h).nonzero().flatten().tolist():  # fewer than h tokens: hash what there is
        seeds[i] = hashing.window_seed(keys[i:i + 1], history[i:i + 1, :int(lengths[i])])[0]
    marked = scheme.reweight(logp, ids, seeds)
    watermarked = torch.ones(len(logp), dtype=torch.bool, device=logp.device)
    if scheme.skip_repeats:
        watermarked = ~repeated_contexts(history, lengths, prompt_lens, h)
        marked = torch.where(watermarked[:, None], marked, logp)
    return logp, marked, ids, watermarked


# --- the vLLM logits processor -------------------------------------------------------------------


class WatermarkLogitsProcessor(_Base):
    """vLLM custom logits processor: the watermark of each request's extra_args["watermark"]."""

    def __init__(self, vllm_config, req_states):
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError("WatermarkLogitsProcessor does not support speculative decoding")
        self.req_states = req_states
        self.config = [None] * req_states.max_num_reqs  # per request slot

    @classmethod
    def validate_params(cls, sampling_params):
        if _config(sampling_params) is None:
            return
        neutral = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0,
                   "presence_penalty": 0.0, "frequency_penalty": 0.0}
        wrong = [k for k, v in neutral.items() if getattr(sampling_params, k, v) != v]
        if getattr(sampling_params, "top_k", 0) not in (0, -1, None):
            wrong.append("top_k")
        if getattr(sampling_params, "logit_bias", None) or getattr(sampling_params, "bad_words", None):
            wrong.append("logit_bias/bad_words")
        if wrong:
            raise ValueError(f"a watermarked request must leave {wrong} at vLLM's neutral values; "
                             "set temperature and top_k in extra_args['watermark'] instead")

    def add_request(self, req_idx, sampling_params):
        self.config[req_idx] = _config(sampling_params)
        return self.config[req_idx] is not None

    def apply(self, logits, ctx):
        slots = ctx.idx_mapping_np
        groups = {}
        for row, slot in enumerate(slots.tolist()):
            config = self.config[slot]
            if config is not None:
                scheme, key, temperature, top_k = config
                groups.setdefault((id(scheme), temperature, top_k), (scheme, [], []))
                groups[(id(scheme), temperature, top_k)][1].append(row)
                groups[(id(scheme), temperature, top_k)][2].append(key)
        if not groups:
            return logits
        if logits.shape[0] != len(slots):
            raise RuntimeError("WatermarkLogitsProcessor does not support speculative decoding")
        device = logits.device
        history_all = self.req_states.all_token_ids.gpu
        prompt_all = self.req_states.prompt_len.gpu
        # Tokens visible to the token being sampled (exact without speculative decoding).
        lengths_np = ctx.seq_lens_upper_bound_np
        for (_, temperature, top_k), (scheme, rows, keys) in groups.items():
            rows_t = torch.tensor(rows, device=device)
            slot_t = ctx.idx_mapping[rows_t].long()
            width = max(int(lengths_np[rows].max()), 1)
            history = history_all[slot_t, :width]
            lengths = torch.as_tensor(lengths_np[rows], device=device)
            keys_t = torch.tensor(keys, dtype=torch.long, device=device)
            _, marked, ids, _ = mark(logits[rows_t], history, lengths, prompt_all[slot_t], keys_t,
                                     scheme, temperature, top_k)
            out = torch.full((len(rows), logits.shape[1]), -math.inf, dtype=logits.dtype, device=device)
            logits[rows_t] = out.scatter(1, ids, marked.to(logits.dtype))
        return logits


# --- from vLLM's output to a Generation ----------------------------------------------------------


def to_generation(output, scheme=None, key=0, temperature=1.0, top_k=50, params=None, index=0):
    """The Generation of one vLLM RequestOutput (output.outputs[index]): text, token ids, and
    for every token p and q over its top_k candidates. The arguments must be those of the
    request. Needs logprobs=top_k in the request and vLLM's default logprobs mode."""
    completion = output.outputs[index]
    prompt_ids = list(output.prompt_token_ids)
    token_ids = list(completion.token_ids)
    if completion.logprobs is None or len(completion.logprobs) != len(token_ids):
        raise ValueError("request the generation with logprobs=top_k (sampling_kwargs does)")
    raw, cand, strings = [], [], []
    for position in completion.logprobs:
        best = sorted(position.items(), key=lambda kv: -kv[1].logprob)[:top_k]
        if len(best) < top_k:
            raise ValueError(f"only {len(best)} log-probabilities per token; need top_k={top_k}")
        cand.append([t for t, _ in best])
        raw.append([lp.logprob for _, lp in best])
        strings.append([lp.decoded_token if lp.decoded_token is not None else str(t) for t, lp in best])
    if not token_ids:
        return Generation(completion.text, [], completion.finish_reason, [], ids=[], prefix_ids=prompt_ids)
    n = len(token_ids)
    full = torch.tensor(prompt_ids + token_ids, dtype=torch.long)
    lengths = torch.arange(len(prompt_ids), len(prompt_ids) + n)
    history = full[None, :].expand(n, -1)
    # The raw values are log-probabilities over the whole vocabulary; outside the top_k they
    # are -inf here, which leaves temperature, top-k and the watermark unchanged.
    vocab = {t: i for i, t in enumerate(sorted({t for c in cand for t in c}))}
    logits = torch.full((n, len(vocab)), -math.inf)
    for j, (c, r) in enumerate(zip(cand, raw)):
        logits[j, [vocab[t] for t in c]] = torch.tensor(r)
    local_to_id = torch.tensor(sorted(vocab))
    logp, marked, local_ids, watermarked = _mark_with_ids(
        logits, local_to_id, history, lengths, torch.full((n,), len(prompt_ids)),
        torch.full((n,), int(key)), make_scheme(scheme, params), temperature, top_k)
    steps, tokens = [], []
    for j in range(n):
        ids_j = local_to_id[local_ids[j]].tolist()
        chosen = ids_j.index(token_ids[j])
        names = dict(zip(cand[j], strings[j]))
        raw_j = dict(zip(cand[j], raw[j]))
        steps.append(Step([names[t] for t in ids_j], logp[j].tolist(), marked[j].tolist(), chosen,
                          bool(watermarked[j]), ids_j, [raw_j[t] for t in ids_j]))
        tokens.append(names[token_ids[j]])
    return Generation(completion.text, tokens, completion.finish_reason, steps, ids=token_ids,
                      prefix_ids=prompt_ids)


def _mark_with_ids(logits, local_to_id, history, lengths, prompt_lens, keys, scheme, temperature, top_k):
    """`mark` on a compacted vocabulary: column c of logits is token local_to_id[c]. The
    watermark must hash the real token ids, so the scheme sees those."""
    if scheme is None:
        return mark(logits, history, lengths, prompt_lens, keys, None, temperature, top_k)

    class Real:  # the scheme, with candidate ids translated to real ids before hashing
        context_width, skip_repeats = scheme.context_width, scheme.skip_repeats

        @staticmethod
        def reweight(logp, ids, seeds):
            return scheme.reweight(logp, local_to_id[ids], seeds)

    return mark(logits, history, lengths, prompt_lens, keys, Real, temperature, top_k)


# --- compact records: what is stored per answer ----------------------------------------------------


def record_from_output(output, index=0, top_k=50):
    """What to store for one answer: the prompt's and the answer's token ids and, for every
    answer token, the top_k candidate ids with the model's raw log-probabilities (normalised
    over the whole vocabulary, before temperature and top-k). p, q and every scorer input are
    rebuilt exactly from this with `generation_from_record`, given the watermark settings."""
    completion = output.outputs[index]
    cand_ids, cand_logp = [], []
    for position in completion.logprobs or []:
        best = sorted(position.items(), key=lambda kv: -kv[1].logprob)[:top_k]
        cand_ids.append([int(t) for t, _ in best])
        # Unrounded: q is rebuilt from these, and rounding could move a tiny q a lot in log
        # space or flip a Gumbel winner on a near-tie.
        cand_logp.append([lp.logprob if math.isfinite(lp.logprob) else -1e30 for _, lp in best])
    return {"prompt_ids": list(output.prompt_token_ids), "token_ids": list(completion.token_ids),
            "text": completion.text, "finish_reason": completion.finish_reason,
            "cand_ids": cand_ids, "cand_logp": cand_logp}


def generation_from_record(record, scheme=None, key=0, temperature=1.0, top_k=50, params=None, tokenizer=None):
    """The Generation (p, q, ids, text) of a stored record. Same arguments as the request.
    With a tokenizer, candidates get their text; without, their ids as strings."""
    def name(t):
        return tokenizer.decode([t]) if tokenizer is not None else str(t)

    logprobs = [{t: SimpleNamespace(logprob=lp, decoded_token=name(t)) for t, lp in zip(ids, lps)}
                for ids, lps in zip(record["cand_ids"], record["cand_logp"])]
    output = SimpleNamespace(prompt_token_ids=record["prompt_ids"], outputs=[SimpleNamespace(
        token_ids=record["token_ids"], logprobs=logprobs, text=record["text"],
        finish_reason=record["finish_reason"])])
    return to_generation(output, scheme, key=key, temperature=temperature, top_k=top_k, params=params)


def load_row(row, tokenizer=None):
    """generation_from_record for one line written by scripts/run_vllm.py."""
    return generation_from_record(row, row.get("scheme"), row.get("key", 0), row.get("temperature", 1.0),
                                  row.get("top_k", 50), row.get("params"), tokenizer)
