"""Tests for src/watermarking/vllm_backend.py without vLLM: its batch state and outputs are
replaced by small stand-ins, and the processor is checked against processor.py (the Hugging
Face path) on the same logits. Run from the repository root:  python -m pytest tests"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from watermarking import KGW, DiPmark, Gumbel, GumbelSoft, SynthID, WatermarkProcessor  # noqa: E402
from watermarking import scorers as S  # noqa: E402
from watermarking.vllm_backend import (WatermarkLogitsProcessor, make_scheme, sampling_kwargs,  # noqa: E402
                                       to_generation, watermark_args)

NAMES = ["KGW", "DiPmark", "Gumbel", "GumbelSoft", "SynthID"]
VOCAB, MAX_REQS, MAX_LEN = 500, 6, 200


def tiny_model():
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(vocab_size=VOCAB, n_embd=32, n_layer=2, n_head=2)).eval()


class FakeEngine:
    """The parts of vLLM the processor reads: per-slot token history and prompt lengths, the
    batch layout of each step, and SamplingParams.extra_args. Runs requests in arbitrary slots
    and batch order, then draws from the processed logits as vLLM's sampler would (vLLM's own
    temperature and top-k are neutral)."""

    def __init__(self):
        self.req_states = SimpleNamespace(
            max_num_reqs=MAX_REQS, vocab_size=VOCAB,
            all_token_ids=SimpleNamespace(gpu=torch.randint(0, VOCAB, (MAX_REQS, MAX_LEN), dtype=torch.int32)),
            prompt_len=SimpleNamespace(gpu=torch.zeros(MAX_REQS, dtype=torch.int32)))
        self.proc = WatermarkLogitsProcessor(SimpleNamespace(speculative_config=None), self.req_states)

    def run(self, model, requests, steps, seed=0):
        """requests: list of (slot, prompt ids, extra_args or None). Returns, per request, the
        generated ids, the raw logprobs dicts, and (inputs, raw logits, processed logits) of
        every step for comparison."""
        gen = torch.Generator().manual_seed(seed)
        seqs = {}
        for slot, prompt, extra in requests:
            # Leftovers of an earlier occupant stay in the history; the processor must ignore them.
            self.req_states.all_token_ids.gpu[slot, :len(prompt)] = torch.tensor(prompt)
            self.req_states.prompt_len.gpu[slot] = len(prompt)
            self.proc.add_request(slot, SimpleNamespace(extra_args=extra))
            seqs[slot] = {"ids": list(prompt), "prompt_len": len(prompt), "out": [], "logprobs": [], "trace": []}
        for step in range(steps):
            order = [r[0] for r in requests]
            if step % 2:
                order = order[::-1]  # batch rows are reordered between steps
            with torch.no_grad():
                raw = torch.stack([model(torch.tensor([seqs[s]["ids"]])).logits[0, -1] for s in order])
            ctx = SimpleNamespace(idx_mapping_np=np.array(order), idx_mapping=torch.tensor(order),
                                  seq_lens_upper_bound_np=np.array([len(seqs[s]["ids"]) for s in order]))
            processed = self.proc.apply(raw.clone(), ctx)
            drawn = torch.multinomial(torch.softmax(processed, -1), 1, generator=gen)[:, 0]
            logprobs = torch.log_softmax(raw, -1)
            for row, slot in enumerate(order):
                seq, token = seqs[slot], int(drawn[row])
                seq["trace"].append((list(seq["ids"]), raw[row], processed[row]))
                top = logprobs[row].topk(50)
                entry = {int(t): SimpleNamespace(logprob=float(v), decoded_token=f"<{int(t)}>")
                         for v, t in zip(top.values, top.indices)}
                entry.setdefault(token, SimpleNamespace(logprob=float(logprobs[row, token]), decoded_token=f"<{token}>"))
                seq["logprobs"].append(entry)
                seq["out"].append(token)
                seq["ids"].append(token)
                self.req_states.all_token_ids.gpu[slot, len(seq["ids"]) - 1] = token
        return seqs


def output(seq):
    return SimpleNamespace(prompt_token_ids=seq["ids"][:seq["prompt_len"]], outputs=[SimpleNamespace(
        token_ids=seq["out"], logprobs=seq["logprobs"], text="".join(f"<{t}>" for t in seq["out"]),
        finish_reason="length")])


@pytest.mark.parametrize("name", NAMES)
def test_processor_matches_the_hugging_face_processor_step_by_step(name):
    model, engine = tiny_model(), FakeEngine()
    requests = [(4, list(range(1, 9)), watermark_args(name, key=42, temperature=0.8, top_k=50)),
                (1, list(range(20, 26)), watermark_args(name, key=7, temperature=0.8, top_k=50)),
                (2, list(range(30, 40)), None),                                  # not watermarked
                (0, list(range(40, 47)), watermark_args(None, temperature=0.8))]  # baseline path
    seqs = engine.run(model, requests, steps=40)
    for slot, prompt, extra in requests:
        scheme = make_scheme(name) if extra and extra["watermark"]["scheme"] else None
        key = extra["watermark"]["key"] if extra else 0
        reference = WatermarkProcessor(scheme, key=key, temperature=0.8, top_k=50, prompt_len=len(prompt))
        for ids, raw, processed in seqs[slot]["trace"]:
            if extra is None:
                assert torch.equal(processed, raw)  # left alone
                continue
            expected = reference(torch.tensor([ids]), raw[None])[0]
            finite = expected > -math.inf
            assert torch.equal(processed > -math.inf, finite)
            assert torch.allclose(processed[finite], expected[finite], atol=1e-5)


@pytest.mark.parametrize("name", NAMES)
def test_to_generation_recovers_p_and_q_and_the_watermark_is_detected(name):
    model, engine = tiny_model(), FakeEngine()
    seqs = engine.run(model, [(3, list(range(1, 9)), watermark_args(name, key=42))], steps=150)
    gen = to_generation(output(seqs[3]), name, key=42)
    assert gen.ids == seqs[3]["out"] and gen.prefix_ids == list(range(1, 9)) and len(gen.steps) == 150
    for step, (ids, raw, processed) in zip(gen.steps, seqs[3]["trace"]):
        assert step.candidate_ids[step.chosen] == gen.ids[len(ids) - 8]
        q = torch.log_softmax(processed, -1)[step.candidate_ids]  # what vLLM drew from
        assert torch.allclose(torch.tensor(step.logp_wm).exp(), q.exp(), atol=1e-5)
        p = torch.log_softmax(raw, -1).topk(50)
        assert step.candidate_ids == p.indices.tolist()
        assert torch.allclose(torch.tensor(step.logp_clean), torch.log_softmax(p.values, -1), atol=1e-5)
        assert torch.allclose(torch.tensor(step.logp_raw), p.values, atol=1e-6)  # full-vocabulary values
        assert len(step.logp_raw) == 50
    scheme = make_scheme(name)
    assert gen.detect(scheme, 42)["z"] > 6 and abs(gen.detect(scheme, 43)["z"]) < 4
    assert S.dec(scheme, 42, gen) < 1e-6 and 0 <= S.cs_min(gen) <= 1


def test_repeated_contexts_are_left_unwatermarked_like_processor_py():
    class Loop(torch.nn.Module):  # a model that likes to repeat "5 6 7 8"
        def forward(self, ids):
            logits = torch.zeros(1, ids.shape[1], VOCAB)
            logits[0, -1, 5 + (int(ids[0, -1]) - 4) % 4] = 12.0  # p ~ 0.97
            return SimpleNamespace(logits=logits)

    engine = FakeEngine()
    seqs = engine.run(Loop(), [(5, [1, 2, 3, 4], watermark_args("SynthID", key=1))], steps=40)
    gen = to_generation(output(seqs[5]), "SynthID", key=1)
    skipped = [not s.watermarked for s in gen.steps]
    assert any(skipped) and not all(skipped)
    reference = WatermarkProcessor(SynthID(), key=1, prompt_len=4)
    for (ids, raw, processed), step in zip(seqs[5]["trace"], gen.steps):
        expected = reference(torch.tensor([ids]), raw[None])[0]
        finite = expected > -math.inf
        assert torch.allclose(processed[finite], expected[finite], atol=1e-5)
        if not step.watermarked:  # q is p at a skipped step
            assert torch.allclose(torch.tensor(step.logp_wm), torch.tensor(step.logp_clean), atol=1e-6)


def test_prompts_shorter_than_the_context_width():
    model, engine = tiny_model(), FakeEngine()
    seqs = engine.run(model, [(2, [7, 9], watermark_args("Gumbel", key=3))], steps=10)
    reference = WatermarkProcessor(Gumbel(), key=3, prompt_len=2)
    for ids, raw, processed in seqs[2]["trace"]:
        assert torch.equal(processed.argmax(), reference(torch.tensor([ids]), raw[None])[0].argmax())


def test_gumbel_with_one_key_repeats_and_with_new_keys_does_not():
    model, engine = tiny_model(), FakeEngine()
    prompt = list(range(1, 9))
    same = engine.run(model, [(0, prompt, watermark_args("Gumbel", key=5)), (1, prompt, watermark_args("Gumbel", key=5))], 30)
    assert same[0]["out"] == same[1]["out"]
    fresh = engine.run(model, [(2, prompt, watermark_args("Gumbel", key=6)), (3, prompt, watermark_args("Gumbel", key=8))], 30)
    assert fresh[2]["out"] != fresh[3]["out"]


def test_request_validation_and_sampling_kwargs():
    kw = sampling_kwargs("KGW", key=1, temperature=0.7, top_k=50, params={"delta": 1.5}, max_tokens=20, seed=3)
    assert kw["temperature"] == 1.0 and kw["top_k"] == 0 and kw["logprobs"] == 50 and kw["max_tokens"] == 20
    assert kw["extra_args"]["watermark"] == {"scheme": "KGW", "params": {"delta": 1.5}, "key": 1,
                                             "temperature": 0.7, "top_k": 50}
    assert make_scheme("KGW", {"delta": 1.5}).delta == 1.5 and make_scheme("KGW", {"delta": 1.5}) is make_scheme("KGW", {"delta": 1.5})
    good = SimpleNamespace(**{k: v for k, v in kw.items() if k != "extra_args"}, extra_args=kw["extra_args"])
    WatermarkLogitsProcessor.validate_params(good)
    for change in ({"temperature": 0.7}, {"top_k": 40}, {"top_p": 0.9}, {"repetition_penalty": 1.2}):
        with pytest.raises(ValueError):
            WatermarkLogitsProcessor.validate_params(SimpleNamespace(**{**vars(good), **change}))
    WatermarkLogitsProcessor.validate_params(SimpleNamespace(extra_args=None, temperature=0.3))  # not ours
    for bad in ({"scheme": "Nope"}, {"key": -1}, {"temperature": 0}):
        with pytest.raises(ValueError):
            watermark_args(**{"scheme": "KGW", **bad})
    with pytest.raises(ValueError, match="speculative"):
        WatermarkLogitsProcessor(SimpleNamespace(speculative_config=object()), FakeEngine().req_states)
    assert FakeEngine().proc.add_request(0, SimpleNamespace(extra_args=None)) is False


def test_to_generation_needs_the_logprobs():
    out = SimpleNamespace(prompt_token_ids=[1, 2], outputs=[SimpleNamespace(token_ids=[3], logprobs=None, text="", finish_reason="length")])
    with pytest.raises(ValueError, match="logprobs"):
        to_generation(out, "KGW")


@pytest.mark.parametrize("scheme", [KGW(), DiPmark(), Gumbel(), SynthID()], ids=lambda s: type(s).__name__)
def test_scorers_read_vllm_generations(scheme):
    name = type(scheme).__name__
    model, engine = tiny_model(), FakeEngine()
    seqs = engine.run(model, [(1, list(range(1, 9)), watermark_args(name, key=42))], steps=60)
    gen = to_generation(output(seqs[1]), name, key=42)
    if name == "KGW":
        masks = S.green_masks(scheme, 42, gen)
        for step, green in zip(gen.steps, masks):
            assert S.invert_kgw(step.logp_wm, green, delta=scheme.delta) == pytest.approx(step.logp_clean, abs=1e-4)
    assert len(S.survival(gen)) == 60 and len(S.leverage(gen)) == 60


def test_generations_survive_a_round_trip_through_json():
    import dataclasses
    import json

    from watermarking.records import Generation

    model, engine = tiny_model(), FakeEngine()
    seqs = engine.run(model, [(1, list(range(1, 9)), watermark_args("Gumbel", key=42))], steps=20)
    gen = to_generation(output(seqs[1]), "Gumbel", key=42)
    back = Generation.from_dict(json.loads(json.dumps(dataclasses.asdict(gen))))
    assert back == gen and S.cs_min(back) == S.cs_min(gen)


@pytest.mark.parametrize("name", NAMES + [None])
def test_compact_records_rebuild_the_same_generation(name):
    import json

    from watermarking.vllm_backend import generation_from_record, load_row, record_from_output

    model, engine = tiny_model(), FakeEngine()
    seqs = engine.run(model, [(1, list(range(1, 9)), watermark_args(name, key=42))], steps=40)
    out = output(seqs[1])
    direct = to_generation(out, name, key=42)
    record = json.loads(json.dumps(record_from_output(out)))
    assert len(record["cand_ids"][0]) == 50 and record["token_ids"] == seqs[1]["out"]
    rebuilt = generation_from_record(record, name, key=42)
    assert rebuilt.ids == direct.ids and rebuilt.prefix_ids == direct.prefix_ids
    for a, b in zip(rebuilt.steps, direct.steps):  # rounding can reorder exact ties: compare per token id
        assert a.watermarked == b.watermarked
        assert a.candidate_ids[a.chosen] == b.candidate_ids[b.chosen]
        for field in ("logp_clean", "logp_wm", "logp_raw"):
            va, vb = dict(zip(a.candidate_ids, getattr(a, field))), dict(zip(b.candidate_ids, getattr(b, field)))
            assert va.keys() == vb.keys()
            assert all(va[t] == pytest.approx(vb[t], abs=1e-4) or va[t] == vb[t] == -math.inf for t in va)
    row = {**record, "scheme": name, "key": 42, "temperature": 1.0, "top_k": 50}
    assert load_row(row).ids == direct.ids
