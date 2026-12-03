"""Plugs a watermark into Hugging Face `generate`.

At every step the processor
  1. applies the temperature and keeps the top_k most likely tokens,
  2. lets the scheme change their probabilities (scheme=None changes nothing: the
     unwatermarked baseline),
  3. hands back log-probabilities over the whole vocabulary, from which `generate` samples.

The watermark has to be the last change to the distribution, so temperature and top-k are
applied here and Hugging Face's own sampling settings must be off. `generate` below does that.
"""
import math

import torch
from transformers import LogitsProcessor, LogitsProcessorList


def repeated_context(input_ids, h, prompt_len):
    """True for each row whose last h tokens were already the context of an earlier generated
    token."""
    if input_ids.shape[1] < h:
        return torch.zeros(len(input_ids), dtype=torch.bool, device=input_ids.device)
    windows = input_ids.unfold(1, h, 1)              # every run of h consecutive tokens
    earlier = windows[:, max(prompt_len - h, 0):-1]  # contexts of the tokens generated so far
    return (earlier == windows[:, -1:]).all(-1).any(-1)


class WatermarkProcessor(LogitsProcessor):
    def __init__(self, scheme=None, key=0, temperature=1.0, top_k=50, prompt_len=0):
        """scheme: KGW(), Gumbel(), SynthID(), DiPmark(), or None for no watermark.
        key: the secret; an int below 2**32, or a tensor with one key per row of the batch.
        prompt_len: number of prompt tokens (only used to skip repeated contexts)."""
        self.scheme, self.key = scheme, key
        self.temperature, self.top_k, self.prompt_len = temperature, top_k, prompt_len

    def __call__(self, input_ids, scores):
        logp = torch.log_softmax(scores.float() / self.temperature, dim=-1)
        logp, ids = logp.topk(min(self.top_k, logp.shape[-1]))
        logp = torch.log_softmax(logp, dim=-1)  # renormalise over the candidates
        if self.scheme is not None:
            marked = self.scheme.reweight(logp, ids, self.scheme.seeds(self.key, input_ids))
            if self.scheme.skip_repeats:
                repeated = repeated_context(input_ids, self.scheme.context_width, self.prompt_len)
                marked = torch.where(repeated[:, None], logp, marked)
            logp = marked
        return torch.full_like(scores, -math.inf, dtype=torch.float32).scatter(-1, ids, logp)


def generate(model, inputs, scheme=None, key=0, temperature=1.0, top_k=50, **kwargs):
    """model.generate with a watermark. `inputs` is the tokenizer's output; extra arguments such
    as max_new_tokens go to model.generate. Returns what model.generate returns: each row is the
    prompt followed by the new tokens."""
    prompt_len = inputs["input_ids"].shape[1]
    processor = WatermarkProcessor(scheme, key, temperature, top_k, prompt_len)
    # The processor did temperature and top-k already, so Hugging Face's own settings (and the
    # model's defaults for them) are switched off here.
    return model.generate(**inputs, logits_processor=LogitsProcessorList([processor]),
                          do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                          repetition_penalty=1.0, **kwargs)
