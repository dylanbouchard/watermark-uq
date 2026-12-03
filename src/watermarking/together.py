"""The same four watermarks, for models served by the Together AI API (no local model).

A watermark has to change the next-token distribution before every single token is drawn. A
hosted API does the drawing itself, so we take that step over:

  1. ask the API for ONE token and read the log-probabilities of its top-k candidates
     (`TogetherLM.next_token`). This is the clean distribution p, cut to the top k;
  2. let the scheme reweight these candidates and draw the token ourselves (`generate`);
  3. append the token to the prompt and repeat.

Wu et al. (2024) watermark GPT-4 in exactly this way, from the top-5 log-probabilities of its
API. The schemes are the ones in schemes.py, unchanged; only the source of p differs from
processor.py. Three things differ from the Hugging Face path and are forced by the API:

  * top-k is at most 20 (the API's limit), not 50;
  * the API returns token strings, not ids, so a token's id is a hash of its string;
  * the prompt's tokens are unknown, so the context of the first tokens is padded with zeros
    (as the SynthID-Text reference code does) instead of the last prompt tokens.

Usage:

    lm = TogetherLM("zai-org/GLM-5.3-Flash")              # reads TOGETHER_API_KEY
    prompt = lm.chat_prompt([{"role": "user", "content": "Who wrote Middlemarch?"}])
    out = generate(lm, prompt, KGW(), key=42, max_new_tokens=200)
    out.text, detect(KGW(), 42, out.tokens)
"""
import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from datetime import datetime

import requests
import torch

from .records import Generation, Step  # noqa: F401  (re-exported)

API_URL = "https://api.together.xyz/v1"
MAX_TOP_K = 20  # the most candidates Together returns per token (5 for some models)

CHATML = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

# The six cheapest serverless models that return 20 candidates per token (16 Nov 2026), each
# set up to answer without a reasoning ("thinking") phase. Checked with
# scripts/check_together.py; the README has the measurements.
#   template: a Jinja chat template (default: the model's own, from the Hugging Face Hub)
#   kwargs:   template variables that switch reasoning off
#   suffix:   text added after the template, so that generation starts at the answer itself
#   stop:     tokens that end the answer
MODELS = {
    "zai-org/GLM-5.3-Flash": {
        "suffix": "</think>",
        "stop": ["<|user|>", "<|endoftext|>", "<|observation|>", "<|assistant|>", "<|system|>"]},
    # Without the empty think block this model decides by itself whether to reason first.
    "ricursive-ai/Ripple-65B-Preview": {
        "template": CHATML, "suffix": "<think>\n\n</think>\n\n",
        "stop": ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]},
    "thinkingmachines/Inkling-2-Small": {
        "kwargs": {"reasoning_effort": "none"}, "suffix": "<|message_model|><|content_text|>",
        "stop": ["<|end_message|>", "<|content_model_end_sampling|>"]},
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": {
        "kwargs": {"thinking": False}, "stop": ["<｜end▁of▁sentence｜>"]},
    "elorian-labs/glimpse-1.0": {
        "template": CHATML, "suffix": "<think>\n\n</think>\n\n",
        "stop": ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]},
    # The Hub template is not the one Together's chat endpoint uses for this model (the system
    # prompt differs), so its prompts are valid but not identical to that endpoint's.
    "MiniMaxAI/MiniMax-M3.1-Flash": {"suffix": "</mm:think>", "stop": ["[e~["]},
}


def token_id(token):
    """A stable 32-bit id for a token string (the API gives no ids)."""
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "big")


def render_template(template, messages, bos_token="", eos_token="", **kwargs):
    """Render a Jinja chat template the way Hugging Face Transformers does."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise ValueError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                          sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals.update(raise_exception=raise_exception,
                       strftime_now=lambda fmt: datetime.now().strftime(fmt))
    kwargs.setdefault("add_generation_prompt", True)
    return env.from_string(template).render(messages=messages, bos_token=bos_token,
                                            eos_token=eos_token, **kwargs)


def hub_template(repo):
    """(template, bos_token, eos_token) of a model on the Hugging Face Hub."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    with open(hf_hub_download(repo, "tokenizer_config.json"), encoding="utf-8") as f:
        config = json.load(f)

    def special(name):
        value = config.get(name) or ""
        return value["content"] if isinstance(value, dict) else value

    template = config.get("chat_template")
    if template is None:  # newer repos keep the template in its own file
        try:
            with open(hf_hub_download(repo, "chat_template.jinja"), encoding="utf-8") as f:
                template = f.read()
        except EntryNotFoundError:
            raise ValueError(f"{repo} has no chat template") from None
    return template, special("bos_token"), special("eos_token")


class TogetherLM:
    """One model on Together, seen as a function: prompt text -> top-k next-token candidates.

    Every answer is cached by prompt, in memory and, with `cache_path`, in an SQLite file. The
    cache is part of the method, not only a saving: Together's log-probabilities for the same
    prompt differ a little from call to call (several replicas serve one model), and with the
    cache the model is one fixed function of the text so far, as watermark theory assumes.
    Without it, Gumbel under one key would not reliably repeat itself."""

    def __init__(self, model, api_key=None, top_k=MAX_TOP_K, cache_path=None, template=None,
                 template_kwargs=None, suffix=None, stop=None, timeout=60, max_retries=8):
        """template: a Jinja chat template; default: the one registered in MODELS, else the
        model's own template from the Hugging Face Hub. template_kwargs, suffix, stop: override
        the MODELS entry (see MODELS for their meaning)."""
        self.model, self.top_k = model, top_k
        self.api_key = api_key or os.environ.get("TOGETHER_API_KEY")
        if not self.api_key:
            raise ValueError("pass api_key or set TOGETHER_API_KEY")
        entry = MODELS.get(model, {})
        self.template = template or entry.get("template")
        self.template_kwargs = entry.get("kwargs", {}) if template_kwargs is None else template_kwargs
        self.suffix = entry.get("suffix", "") if suffix is None else suffix
        self.stop = set(entry.get("stop", ()) if stop is None else stop)
        self.timeout, self.max_retries = timeout, max_retries
        self.calls = self.prompt_tokens = 0  # API usage so far (cache hits are free)
        self._special = ("", "")
        self._session = requests.Session()
        self._lock = threading.Lock()
        self._memory = {}
        self._db = None
        if cache_path:
            self._db = sqlite3.connect(cache_path, check_same_thread=False)
            self._db.execute("CREATE TABLE IF NOT EXISTS next_token (k TEXT PRIMARY KEY, v TEXT)")

    # --- prompts -----------------------------------------------------------------------------

    def chat_prompt(self, messages, **kwargs):
        """The raw prompt for a chat: the model's chat template applied to `messages`
        ([{"role": ..., "content": ...}]), ending where the assistant's answer starts."""
        if self.template is None:
            self.template, *self._special = hub_template(self.model)
            self.stop = self.stop or {self._special[1]}  # unregistered model: its EOS token
        bos, eos = self._special
        return render_template(self.template, messages, bos, eos,
                               **{**self.template_kwargs, **kwargs}) + self.suffix

    # --- the API -----------------------------------------------------------------------------

    def post(self, path, body):
        """POST to the API; retries rate limits, server errors and network errors."""
        for attempt in range(self.max_retries + 1):
            try:
                r = self._session.post(f"{API_URL}/{path}", json=body, timeout=self.timeout,
                                       headers={"Authorization": f"Bearer {self.api_key}"})
                if r.status_code == 200:
                    return r.json()
                retry = r.status_code == 429 or r.status_code >= 500
                error = f"Together API error {r.status_code}: {r.text[:300]}"
            except (requests.ConnectionError, requests.Timeout) as e:
                retry, error = True, f"Together API unreachable: {e!r}"
            if not retry or attempt == self.max_retries:
                raise RuntimeError(error)
            time.sleep(min(2 ** attempt, 30) * (0.5 + random.random() / 2))

    def next_token(self, prompt):
        """The candidates for the token after `prompt`: [(token, log-probability), ...], most
        likely first, at most top_k. The log-probabilities are the model's own, before any
        temperature (the API reports them like that whatever sampling settings are sent)."""
        key = hashlib.sha256(f"{self.model}\0{self.top_k}\0{prompt}".encode("utf-8")).hexdigest()
        with self._lock:
            if key not in self._memory and self._db is not None:
                row = self._db.execute("SELECT v FROM next_token WHERE k = ?", (key,)).fetchone()
                if row:
                    self._memory[key] = [tuple(c) for c in json.loads(row[0])]
            if key in self._memory:
                return self._memory[key]
        # ignore_eos: without it some models return no log-probabilities whenever the token the
        # API draws for itself is the end of the answer.
        reply = self.post("completions", {"model": self.model, "prompt": prompt, "max_tokens": 1,
                                          "logprobs": self.top_k, "temperature": 1, "top_p": 1,
                                          "ignore_eos": True})
        try:
            top = reply["choices"][0]["logprobs"]["top_logprobs"][0]
        except (KeyError, IndexError, TypeError):
            top = None
        if not top:
            raise RuntimeError(f"{self.model} returned no top log-probabilities")
        # A token that is half a character (its text is the replacement sign) or empty cannot
        # be appended to a text prompt, so it is not a candidate. Sorting by (log-probability,
        # token) makes the order independent of the API's; the API can also add a 21st entry
        # (the token it drew itself), which the cut to top_k removes again.
        candidates = sorted(((t, lp) for t, lp in top.items() if t and "�" not in t),
                            key=lambda c: (-c[1], c[0]))[:self.top_k]
        with self._lock:
            self.calls += 1
            self.prompt_tokens += reply.get("usage", {}).get("prompt_tokens", 0)
            candidates = self._memory.setdefault(key, candidates)  # the first answer wins
            if self._db is not None:
                self._db.execute("INSERT OR IGNORE INTO next_token VALUES (?, ?)",
                                 (key, json.dumps(candidates)))
                self._db.commit()
        return candidates


def _context(ids, h):
    """The last h token ids; before the answer has h tokens, zeros stand in for the prompt."""
    return ([0] * h + ids)[len(ids):]


def generate(lm, prompt, scheme=None, key=0, temperature=1.0, top_k=MAX_TOP_K,
             max_new_tokens=256, generator=None):
    """Continue the raw text `prompt` (for a chat: lm.chat_prompt(messages)) token by token.

    scheme: KGW(), Gumbel(), SynthID(), DiPmark(), or None for the unwatermarked baseline
    through exactly the same path. key: the secret, an int below 2**32. generator: a
    torch.Generator for the random draw from q (the draw is not part of the watermark; a new
    key, not a new generator, changes the watermark's own randomness)."""
    if top_k > lm.top_k:
        raise ValueError(f"top_k={top_k} exceeds the {lm.top_k} candidates the model is asked for")
    h = scheme.context_width if scheme is not None else 0
    text, tokens, ids, steps, seen = "", [], [], [], set()
    finish_reason = "length"
    for _ in range(max_new_tokens):
        candidates = lm.next_token(prompt + text)[:top_k]
        logp = torch.tensor([[lp for _, lp in candidates]], dtype=torch.float32)
        logp = torch.log_softmax(logp / temperature, dim=-1)  # temperature, renormalised over the top k
        marked, watermarked = logp, False
        if scheme is not None:
            context = tuple(_context(ids, h))
            # SynthID and DiPmark leave a step alone if its context already occurred in this answer.
            if not (scheme.skip_repeats and context in seen):
                seeds = scheme.seeds(key, torch.tensor([context], dtype=torch.long))
                cand_ids = torch.tensor([[token_id(t) for t, _ in candidates]], dtype=torch.long)
                marked, watermarked = scheme.reweight(logp, cand_ids, seeds), True
            seen.add(context)
        chosen = torch.multinomial(marked.exp(), 1, generator=generator).item()
        token = candidates[chosen][0]
        steps.append(Step([t for t, _ in candidates], logp[0].tolist(), marked[0].tolist(),
                          chosen, watermarked, [token_id(t) for t, _ in candidates]))
        tokens.append(token)
        ids.append(token_id(token))
        if token in lm.stop:
            finish_reason = "stop"
            break
        text += token
    return Generation(text, tokens, finish_reason, steps, ids=ids)


def generate_many(lm, prompts, scheme=None, keys=0, workers=8, **kwargs):
    """`generate` for a list of prompts, `workers` at a time. keys: one key for all, or a list
    with one key per prompt (the same prompt repeated with different keys gives key-refreshed
    samples). Returns the Generations in the order of `prompts`."""
    from concurrent.futures import ThreadPoolExecutor

    keys = keys if isinstance(keys, (list, tuple)) else [keys] * len(prompts)
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda pk: generate(lm, pk[0], scheme, pk[1], **kwargs),
                             zip(prompts, keys, strict=True)))


def detect(scheme, key, tokens):
    """Test the tokens of an answer (Generation.tokens) for the watermark of `key`.
    Returns {"z", "p", "n"} as Scheme.detect does. Needs no API call."""
    h = scheme.context_width
    return scheme.detect(key, [0] * h + [token_id(t) for t in tokens], prompt_len=h)
