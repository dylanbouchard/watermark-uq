"""Tests for scripts/run_claim_reflexive.py, with vLLM replaced by a stand-in (no GPU needed).
Run from the repository root:  python -m pytest tests"""
import gzip
import json
import math
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from test_reflexive import FakeLLM  # noqa: E402

SCHEMES = [None, "KGW", "DiPmark", "Gumbel", "SynthID"]


def test_verb_claim_score():
    import run_claim_reflexive as r
    assert r.verb_claim_score("Almost certain (100%)") == 1.0
    assert r.verb_claim_score("very good chance.") == 0.8
    assert r.verb_claim_score("No chance (0%)") == 0.0
    assert math.isnan(r.verb_claim_score("unsure"))


def test_claim_reflexive_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM, SamplingParams=types.SimpleNamespace))
    import run_claim_reflexive as r

    prompts = tmp_path / "factscore_100w.jsonl"
    items = [{"id": f"q{i}", "answers": ["wiki"], "meta": {"entity": f"P{i}"}, "messages": [
        {"role": "user", "content": f"Tell me a bio of P{i} in about 100 words."}]} for i in range(2)]
    prompts.write_text("".join(json.dumps(it) + "\n" for it in items))
    answers, claims = tmp_path / "a.jsonl.gz", tmp_path / "m.claims.jsonl.gz"
    with gzip.open(answers, "wt") as fa, gzip.open(claims, "wt") as fc:
        for it in items:
            for s in SCHEMES:
                fa.write(json.dumps({"id": it["id"], "scheme": s, "variant": "fixed", "sample": 0, "key": 42}) + "\n")
                fa.write(json.dumps({"id": it["id"], "scheme": s, "variant": "fresh", "sample": 0, "key": 43}) + "\n")
                fc.write(json.dumps({"id": it["id"], "scheme": s, "claims": [f"C1-{s}", f"C2-{s}", f"C3-{s}"]}) + "\n")
    out = tmp_path / "out.jsonl.gz"
    monkeypatch.setattr(sys, "argv", ["run_claim_reflexive.py", "--model", "m", "--prompts", str(prompts),
                                      "--answers", str(answers), "--claims", str(claims), "--out", str(out),
                                      "--retries", "0"])
    FakeLLM.calls.clear()
    r.main()

    rows = [json.loads(line) for line in gzip.open(out, "rt")]
    assert len(rows) == 2 * 5 * 3 * 2  # questions x conditions x claims x tasks
    for row in rows:
        assert row["key"] == 42 and row["claim"].endswith(f"-{row['scheme']}")
        assert len(row["cand_ids"][0]) == 50
    # every claim is judged under its own response's condition, without detokenizing
    for prompts_sent, params in FakeLLM.calls:
        for p, sp in zip(prompts_sent, params):
            assert sp.detokenize is False
            scheme = (sp.extra_args or {}).get("watermark", {}).get("scheme")
            assert f"-{scheme}" in p
    sent = [p for prompts_sent, _ in FakeLLM.calls for p in prompts_sent]
    assert any(p.startswith("<user>We are writing an answer to this question: Tell me a bio of P0 in about 100 words.")
               and "Here is the claim: C2-KGW\n\nNow your answer is: \n" in p for p in sent)
    assert any(p == "<user>The following claim is about P1. Is the claim true or false? (Answer with only one word "
               "True/False)\n\nClaim: C3-None<assistant>" for p in sent)


class StubbornLLM(FakeLLM):
    """Like FakeLLM, but replies with a bio sentence (no confidence phrase) to the first two
    verbal-confidence prompts of each claim, then with a phrase."""
    seen = {}

    def get_tokenizer(self):
        tok = super().get_tokenizer()
        tok.decode = lambda ids, skip_special_tokens=True: {7: "Almost certain (100%)", 8: "X is a footballer."}.get(ids[-1], "True")
        return tok

    def generate(self, prompts, params):
        outs = super().generate(prompts, params)
        for p, o in zip(prompts, outs):
            if "Describe how likely" in p:
                n = StubbornLLM.seen[p] = StubbornLLM.seen.get(p, 0) + 1
                o.outputs[0].token_ids = [3, 8] if n <= 2 else [3, 7]
        return outs


def test_verbal_retries(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=StubbornLLM, SamplingParams=types.SimpleNamespace))
    import run_claim_reflexive as r

    prompts = tmp_path / "factscore_100w.jsonl"
    prompts.write_text(json.dumps({"id": "q0", "answers": ["w"], "meta": {"entity": "P0"}, "messages": [
        {"role": "user", "content": "Tell me a bio of P0 in about 100 words."}]}) + "\n")
    answers, claims = tmp_path / "a.jsonl.gz", tmp_path / "m.claims.jsonl.gz"
    with gzip.open(answers, "wt") as fa, gzip.open(claims, "wt") as fc:
        for s in (None, "Gumbel"):
            fa.write(json.dumps({"id": "q0", "scheme": s, "variant": "fixed", "sample": 0, "key": 42}) + "\n")
            fc.write(json.dumps({"id": "q0", "scheme": s, "claims": [f"C1-{s}", f"C2-{s}"]}) + "\n")
    out = tmp_path / "out.jsonl.gz"
    monkeypatch.setattr(sys, "argv", ["run_claim_reflexive.py", "--model", "m", "--prompts", str(prompts),
                                      "--answers", str(answers), "--claims", str(claims), "--out", str(out)])
    StubbornLLM.seen.clear()
    r.main()
    verbal = [json.loads(l) for l in gzip.open(out, "rt") if '"verb_claim"' in l]
    assert len(verbal) == 4
    for row in verbal:
        assert row["verb_score"] == 1.0 and row["attempts"] == 3
        assert row["failed_texts"] == ["X is a footballer.", "X is a footballer."]
        assert row["key"] == (42 + 2 * r.RETRY_KEY_STEP if row["scheme"] else 42) and row["first_key"] == 42
