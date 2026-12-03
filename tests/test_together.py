"""Tests for src/watermarking/together.py. No network: the API is replaced by a fake model.
Run from the repository root:  python -m pytest tests"""
import hashlib
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from watermarking import KGW, DiPmark, Gumbel, SynthID  # noqa: E402
from watermarking.together import (CHATML, MODELS, TogetherLM, detect, generate,  # noqa: E402
                                   generate_many, render_template, token_id)

VOCAB = [f" w{i}" for i in range(300)]


def name(scheme):
    return type(scheme).__name__


class FakeLM:
    """Stands in for TogetherLM: a fixed random 20-candidate distribution for every prompt."""

    top_k, stop = 20, {"<eos>"}

    def __init__(self, eos_after=None):
        self.eos_after = eos_after  # the model ends its answer after this many characters

    def next_token(self, prompt):
        if self.eos_after is not None and len(prompt) >= self.eos_after:
            return [("<eos>", 0.0)]
        rng = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:7], "big"))
        tokens = [VOCAB[i] for i in torch.randperm(len(VOCAB), generator=rng)[:20]]
        logp = torch.log_softmax(torch.randn(20, generator=rng), -1).sort(descending=True).values
        return list(zip(tokens, logp.tolist()))


def lm_with_replies(replies):
    """A real TogetherLM whose HTTP calls are answered from `replies` (a list, used in order)."""
    lm = TogetherLM("some/model", api_key="unused", stop=["<eos>"])
    lm.bodies = []

    def post(path, body):
        lm.bodies.append((path, body))
        return {"choices": [{"logprobs": {"top_logprobs": [replies.pop(0)]}}], "usage": {"prompt_tokens": 7}}

    lm.post = post
    return lm


@pytest.mark.parametrize("scheme", [KGW(), Gumbel(), SynthID(), DiPmark()], ids=name)
def test_detector_finds_the_watermark_only_with_the_right_key(scheme):
    lm = FakeLM()
    marked = generate(lm, "prompt", scheme, key=42, max_new_tokens=200)
    plain = generate(lm, "prompt", None, max_new_tokens=200)
    assert detect(scheme, 42, marked.tokens)["z"] > 6
    assert abs(detect(scheme, 43, marked.tokens)["z"]) < 4  # wrong key
    assert abs(detect(scheme, 42, plain.tokens)["z"]) < 4   # no watermark
    # Every token is scored, the first ones too (only a repeated context + token pair is not).
    assert 190 <= detect(scheme, 42, marked.tokens)["n"] <= 200


@pytest.mark.parametrize("scheme", [None, KGW(), Gumbel(), SynthID(), DiPmark()], ids=name)
def test_steps_record_the_clean_and_the_watermarked_distribution(scheme):
    lm = FakeLM()
    out = generate(lm, "prompt", scheme, key=1, temperature=0.7, top_k=10, max_new_tokens=30)
    assert "".join(out.tokens) == out.text and out.finish_reason == "length"
    text = ""
    for step, token in zip(out.steps, out.tokens):
        candidates = lm.next_token("prompt" + text)[:10]
        expected = torch.log_softmax(torch.tensor([lp for _, lp in candidates]) / 0.7, -1)  # p: temperature, top-k
        assert step.candidates == [t for t, _ in candidates] and step.candidates[step.chosen] == token
        assert torch.allclose(torch.tensor(step.logp_clean), expected, atol=1e-5)
        assert math.isclose(sum(math.exp(lp) for lp in step.logp_wm), 1.0, abs_tol=1e-4)  # q is a distribution
        assert step.logp_wm[step.chosen] > -math.inf  # ... and the token was drawn from it
        assert step.watermarked == (scheme is not None)
        if scheme is None:
            assert step.logp_wm == step.logp_clean
        text += token
    assert out.logprobs("clean") == [s.logp_clean[s.chosen] for s in out.steps]
    assert out.logprobs("wm") == [s.logp_wm[s.chosen] for s in out.steps]


def test_gumbel_with_one_key_repeats_itself_and_the_others_do_not():
    lm = FakeLM()
    a, b = (generate(lm, "prompt", Gumbel(), key=5, max_new_tokens=60) for _ in range(2))
    assert a.tokens == b.tokens
    assert all(max(step.logp_wm) == 0.0 for step in a.steps)  # q is a point mass
    assert generate(lm, "prompt", Gumbel(), key=6, max_new_tokens=60).tokens != a.tokens
    for scheme in (KGW(), SynthID(), DiPmark()):
        a, b = (generate(lm, "prompt", scheme, key=5, max_new_tokens=60) for _ in range(2))
        assert a.tokens != b.tokens


@pytest.mark.parametrize("scheme", [Gumbel(), SynthID(), DiPmark()], ids=name)
def test_first_token_keeps_the_models_distribution_on_average_over_keys(scheme):
    lm = FakeLM()
    candidates = lm.next_token("prompt")
    counts = dict.fromkeys((t for t, _ in candidates), 0)
    n = 2000
    for out in generate_many(lm, ["prompt"] * n, scheme, keys=list(range(n)), max_new_tokens=1, workers=1):
        counts[out.tokens[0]] += 1
    for token, logp in candidates[:5]:
        p = math.exp(logp)
        assert abs(counts[token] / n - p) < 4 * math.sqrt(p * (1 - p) / n)


def test_repeated_contexts_are_left_unwatermarked():
    class Loop:  # a model that can only repeat " a", so every context of 4 tokens recurs
        top_k, stop = 20, set()

        def next_token(self, prompt):
            return [(" a", math.log(0.5)), (" b", math.log(0.5))] if prompt == "p" else [(" a", 0.0)]

    out = generate(Loop(), "p", SynthID(), key=1, max_new_tokens=12)
    # Contexts: 0000, 000t, 00ta, 0taa, taaa are new; from then on the context is aaaa.
    new = 5 if out.tokens[0] == " a" else 6
    assert [s.watermarked for s in out.steps] == [True] * new + [False] * (12 - new)
    assert detect(SynthID(), 1, out.tokens)["n"] == new
    assert all(s.watermarked for s in generate(Loop(), "p", KGW(), key=1, max_new_tokens=12).steps)


def test_generation_stops_at_a_stop_token():
    out = generate(FakeLM(eos_after=len("prompt") + 40), "prompt", KGW(), key=1, max_new_tokens=200)
    assert out.finish_reason == "stop" and out.tokens[-1] == "<eos>"
    assert out.text == "".join(out.tokens[:-1]) and len(out.steps) == len(out.tokens)


def test_next_token_sorts_filters_caches_and_asks_for_one_token(tmp_path):
    reply = {" b": -1.2, " a": -0.4, "": -0.1, "�": -0.2, " c": -1.2, **{f" x{i}": -5.0 - i for i in range(19)}}
    lm = lm_with_replies([reply, {" other": 0.0}])
    candidates = lm.next_token("Hello")
    # Unusable tokens are dropped, ties are ordered by token, and at most 20 candidates remain.
    assert candidates[:3] == [(" a", -0.4), (" b", -1.2), (" c", -1.2)] and len(candidates) == 20
    assert lm.next_token("Hello") == candidates and len(lm.bodies) == 1  # second call: from the cache
    path, body = lm.bodies[0]
    assert path == "completions" and body["prompt"] == "Hello"
    assert (body["max_tokens"], body["logprobs"], body["temperature"]) == (1, 20, 1)
    assert (lm.calls, lm.prompt_tokens) == (1, 7)

    # The SQLite cache survives a new object; a different prompt is a new call.
    first = TogetherLM("some/model", api_key="unused", cache_path=tmp_path / "cache.db")
    first.post = lambda path, body: {"choices": [{"logprobs": {"top_logprobs": [reply]}}], "usage": {}}
    first.next_token("Hello")
    second = TogetherLM("some/model", api_key="unused", cache_path=tmp_path / "cache.db")
    second.post = lambda path, body: pytest.fail("the cache should have answered")
    assert second.next_token("Hello") == candidates


def test_a_reply_without_log_probabilities_is_an_error():
    lm = TogetherLM("some/model", api_key="unused")
    lm.post = lambda path, body: {"choices": [{"logprobs": None}]}
    with pytest.raises(RuntimeError, match="no top log-probabilities"):
        lm.next_token("Hello")


def test_generate_through_the_real_class():
    replies = [{" Paris": -0.1, " Lyon": -3.0}, {".": -0.2, "!": -2.0}, {"<eos>": 0.0}]
    out = generate(lm_with_replies(replies), "Q: capital of France? A:", None, max_new_tokens=10)
    assert out.finish_reason == "stop" and out.tokens[-1] == "<eos>" and out.text in {
        " Paris.", " Paris!", " Lyon.", " Lyon!"}


def test_top_k_cannot_exceed_what_the_model_returns():
    with pytest.raises(ValueError, match="top_k"):
        generate(FakeLM(), "prompt", top_k=50)


def test_token_ids_are_stable_32_bit_numbers():
    assert token_id(" Paris") == token_id(" Paris") != token_id("Paris")
    assert all(0 <= token_id(t) < 2**32 for t in VOCAB)
    assert len({token_id(t) for t in VOCAB}) == len(VOCAB)


def test_chat_prompt_applies_template_kwargs_and_suffix():
    messages = [{"role": "user", "content": "Hi"}]
    chatml = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    assert render_template(CHATML, messages) == chatml
    lm = TogetherLM("elorian-labs/glimpse-1.0", api_key="unused")
    assert lm.chat_prompt(messages) == chatml + "<think>\n\n</think>\n\n" and "<|im_end|>" in lm.stop
    lm = TogetherLM("some/model", api_key="unused", template="{{ bos_token }}{{ messages[0].content }}|{{ mode }}",
                    template_kwargs={"mode": "chat"}, suffix=">")
    assert lm.chat_prompt(messages) == "Hi|chat>" and lm.chat_prompt(messages, mode="x") == "Hi|x>"
    assert all(TogetherLM(m, api_key="unused").stop for m in MODELS)
