"""Tests for src/watermarking. Run from the repository root:  python -m pytest tests"""
import sys
from pathlib import Path

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from watermarking import KGW, DiPmark, Gumbel, GumbelSoft, SynthID, WatermarkProcessor, generate  # noqa: E402


def name(scheme):
    return type(scheme).__name__


def tiny_model():
    """GPT-2 with random weights: nothing to download, runs in a second."""
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=500, n_embd=32, n_layer=2, n_head=2, pad_token_id=0)
    return GPT2LMHeadModel(config).eval()


def prompt(rows=1):
    ids = torch.arange(1, 9).repeat(rows, 1)  # 8 prompt tokens
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


@pytest.mark.parametrize("scheme", [Gumbel(), SynthID(), DiPmark()], ids=name)
def test_unbiased_schemes_keep_the_distribution_on_average(scheme):
    torch.manual_seed(0)
    n, k = 20_000, 8
    logp = torch.log_softmax(torch.randn(k), -1).repeat(n, 1)
    ids = torch.arange(k).repeat(n, 1)
    seeds = scheme.seeds(key=torch.arange(n), input_ids=torch.zeros(n, 4, dtype=torch.long))
    average = scheme.reweight(logp, ids, seeds).exp().mean(0)  # over n different keys
    assert torch.allclose(average, logp[0].exp(), atol=0.015)


def test_kgw_adds_delta_to_green_tokens():
    torch.manual_seed(0)
    scheme = KGW(gamma=0.25, delta=2.0)
    logp = torch.log_softmax(torch.randn(1, 50), -1)
    ids = torch.arange(50)[None]
    seeds = scheme.seeds(key=1, input_ids=torch.tensor([[3, 1, 4]]))
    green = scheme.green(seeds, ids)[0]
    change = (scheme.reweight(logp, ids, seeds) - logp)[0]
    assert 0 < green.sum() < 50
    assert torch.allclose(change[green], change[~green][0] + 2.0, atol=1e-4)


@pytest.mark.parametrize("scheme", [KGW(), Gumbel(), GumbelSoft(), SynthID(), DiPmark()], ids=name)
def test_detector_finds_the_watermark_only_with_the_right_key(scheme):
    model = tiny_model()
    marked = generate(model, prompt(), scheme, key=42, max_new_tokens=200)[0]
    plain = generate(model, prompt(), None, max_new_tokens=200)[0]
    assert scheme.detect(42, marked, prompt_len=8)["z"] > 6
    assert abs(scheme.detect(43, marked, prompt_len=8)["z"]) < 4  # wrong key
    assert abs(scheme.detect(42, plain, prompt_len=8)["z"]) < 4   # no watermark


def test_generate_ignores_the_models_own_sampling_defaults():
    """Models ship with defaults such as temperature 0.7. They must not change our sampling."""
    model, inputs = tiny_model(), prompt(rows=3)
    with torch.no_grad():
        logits = model(**inputs).logits[:, -1]
    expected = WatermarkProcessor(None, temperature=0.7, top_k=20)(inputs["input_ids"], logits)

    model.generation_config.update(temperature=0.3, top_k=5, top_p=0.5, repetition_penalty=1.5)
    out = generate(model, inputs, None, temperature=0.7, top_k=20, max_new_tokens=3,
                   output_scores=True, return_dict_in_generate=True)
    assert torch.allclose(out.scores[0], expected, atol=1e-5)
    assert (out.scores[0] > -torch.inf).sum(-1).tolist() == [20, 20, 20]


def test_repeated_contexts_are_left_unwatermarked():
    torch.manual_seed(0)
    scheme, scores = SynthID(), torch.randn(2, 500)
    fresh = [9, 9, 9, 9] + [1, 2, 3, 4, 5, 6, 7, 8]   # 4 prompt tokens, then generated ones
    again = [9, 9, 9, 9] + [1, 2, 3, 4, 5, 1, 2, 3, 4]  # the context 1 2 3 4 occurred before
    input_ids = [torch.tensor([row]) for row in (fresh, again)]
    marked = [WatermarkProcessor(scheme, key=1, prompt_len=4)(i, s[None]) for i, s in zip(input_ids, scores)]
    plain = [WatermarkProcessor(None)(i, s[None]) for i, s in zip(input_ids, scores)]
    assert not torch.allclose(marked[0], plain[0])
    assert torch.equal(marked[1], plain[1])
    # The detector skips that step too: 10 generated tokens, 9 scored.
    assert scheme.detect(1, again + [5], prompt_len=4)["n"] == 9
    # Schemes that watermark every step still score a repeated context + token pair only once.
    assert KGW().detect(1, [5, 6, 5, 6, 5, 6])["n"] == 2


def test_one_key_per_row_and_gumbel_with_one_key_repeats_itself():
    model, scheme = tiny_model(), Gumbel()
    out = generate(model, prompt(rows=2), scheme, key=torch.tensor([1, 2]), max_new_tokens=100)
    assert scheme.detect(1, out[0], prompt_len=8)["z"] > 6
    assert scheme.detect(2, out[1], prompt_len=8)["z"] > 6
    assert abs(scheme.detect(2, out[0], prompt_len=8)["z"]) < 4
    # Same key and same prompt: Gumbel always picks the same tokens, so the samples are identical.
    same = generate(model, prompt(rows=2), scheme, key=5, max_new_tokens=100)
    assert torch.equal(same[0], same[1])
