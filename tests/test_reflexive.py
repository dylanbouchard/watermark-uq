"""Tests for scripts/run_reflexive.py, with vLLM replaced by a stand-in (no GPU needed).
Run from the repository root:  python -m pytest tests"""
import gzip
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

SCHEMES = [None, "KGW", "DiPmark", "Gumbel", "SynthID"]


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{i}" for i in ids)


class FakeLLM:
    """Answers every prompt with two tokens and a 50-candidate distribution per token; records
    what it was asked."""
    calls = []

    def __init__(self, model, **kwargs):
        self.kwargs = kwargs

    def get_tokenizer(self):
        return FakeTokenizer()

    def generate(self, prompts, params):
        FakeLLM.calls.append((list(prompts), list(params)))
        outs = []
        for prompt in prompts:
            logprobs = [{t: SimpleNamespace(logprob=math.log(1 / 64) - 0.01 * t, decoded_token=None) for t in range(50)}
                        for _ in range(2)]
            outs.append(SimpleNamespace(prompt_token_ids=[1, 2, 3], outputs=[SimpleNamespace(
                token_ids=[3, 7], logprobs=logprobs, text="", finish_reason="stop")]))
        return outs


def test_reflexive_pass_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM, SamplingParams=SimpleNamespace))
    import run_reflexive

    prompts = tmp_path / "triviaqa_1000.jsonl"
    items = [{"id": f"q{i}", "answers": ["x"], "messages": [{"role": "user", "content": f"Answer.\n\nQuestion: Q{i}?"}]}
             for i in range(3)]
    prompts.write_text("".join(json.dumps(it) + "\n" for it in items))
    answers = tmp_path / "answers.jsonl.gz"
    with gzip.open(answers, "wt") as f:
        for it in items:
            for scheme in SCHEMES:
                for variant, n in (("fixed", 6), ("fresh", 5)):
                    for i in range(n):
                        f.write(json.dumps({"id": it["id"], "scheme": scheme, "variant": variant, "sample": i,
                                            "key": 42 if variant == "fixed" else 43 + i,
                                            "text": f"{variant}{i}-{scheme}", "token_ids": [5]}) + "\n")
    out = tmp_path / "out.jsonl.gz"
    monkeypatch.setattr(sys, "argv", ["run_reflexive.py", "--model", "m", "--prompts", str(prompts),
                                      "--answers", str(answers), "--out", str(out)])
    FakeLLM.calls.clear()
    run_reflexive.main()

    rows = [json.loads(line) for line in gzip.open(out, "rt")]
    assert len(rows) == 3 * 10  # per question: 5 conditions x 2 tasks, each judged under its own condition
    for row in rows:
        assert row["task"] in ("ptrue", "verb_2s") and row["text"] == "t3 t7"
        assert len(row["cand_ids"]) == 2 and len(row["cand_ids"][0]) == 50
        assert row["variant"] == "fixed" and row["scheme"] == row["answer_scheme"] and row["key"] == 42
    # Every call judged the original answer (fixed, sample 0) of its own condition, and ran without detokenizing.
    for (prompts_sent, params) in FakeLLM.calls:
        assert all("fixed0-" in p for p in prompts_sent)
        assert all(p.detokenize is False for p in params)
    by_scheme = {}
    for (prompts_sent, params) in FakeLLM.calls:
        for p, sp in zip(prompts_sent, params):
            by_scheme.setdefault(p.split("fixed0-")[1].split("<")[0].split("\n")[0], set()).add(
                (sp.extra_args or {}).get("watermark", {}).get("scheme"))
    assert by_scheme["None"] == {None}
    for s in SCHEMES[1:]:
        assert by_scheme[s] == {s}  # judged only under its own scheme
    # verb_2s puts the answer in an assistant turn; P(True) uses LM-Polygraph's prompt.
    sent = [p for prompts_sent, _ in FakeLLM.calls for p in prompts_sent]
    assert any("<assistant>fixed0-KGW<user>Provide the probability that your guess is correct" in p for p in sent)
    assert any("Possible answer:fixed0-KGW\n Is the possible answer:\n (A) True\n (B) False" in p for p in sent)


def test_ptrue_uqlm_task(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM, SamplingParams=SimpleNamespace))
    import run_reflexive

    prompts = tmp_path / "nq_open_1000.jsonl"
    item = {"id": "q0", "answers": ["x"], "messages": [{"role": "user", "content": "Answer.\n\nQuestion: Q0?"}]}
    prompts.write_text(json.dumps(item) + "\n")
    answers = tmp_path / "answers.jsonl.gz"
    with gzip.open(answers, "wt") as f:
        for scheme in SCHEMES:
            f.write(json.dumps({"id": "q0", "scheme": scheme, "variant": "fixed", "sample": 0, "key": 42,
                                "text": f"ans-{scheme}", "token_ids": [5]}) + "\n")
    out = tmp_path / "out.jsonl.gz"
    monkeypatch.setattr(sys, "argv", ["run_reflexive.py", "--model", "m", "--prompts", str(prompts), "--answers",
                                      str(answers), "--out", str(out), "--tasks", "ptrue_uqlm"])
    FakeLLM.calls.clear()
    run_reflexive.main()
    rows = [json.loads(line) for line in gzip.open(out, "rt")]
    assert len(rows) == 5 and all(r["task"] == "ptrue_uqlm" and r["scheme"] == r["answer_scheme"] for r in rows)
    sent = [p for prompts_sent, _ in FakeLLM.calls for p in prompts_sent]
    assert all(p.startswith("<system>\nYour task is to determine whether a given answer to a question is correct.")
               for p in sent)
    assert any("<user>\n    Question: Answer.\n\nQuestion: Q0?\n    \n    Proposed Answer: ans-KGW\n\n    Is the proposed"
               in p for p in sent)
