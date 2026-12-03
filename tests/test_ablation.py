"""Tests for scripts/run_ablation.py and scripts/score_ablation.py.
No GPU, no network, no model: the language model, the agreement model (NLI) and the embedding model
are replaced by stand-ins, and the tables are made from small made-up result files.
Run from the repository root:  python -m pytest tests/test_ablation.py"""
import gzip
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_ablation as R  # noqa: E402
import score_ablation as A  # noqa: E402

ITEMS = [{"id": f"q{i}", "messages": [{"role": "user", "content": f"Question {i}?"}]} for i in range(4)]
ITEMS.append(ITEMS[0])  # one question is listed twice, as happens in data/triviaqa_1000.jsonl
SCHEMES = ["none", "SynthID", "GumbelSoft"]
ECHO = "Begin your reply with exactly this code"  # from the echo instruction (scorers.salted)
ARGS = types.SimpleNamespace(m=5, cap=10, key=42, max_tokens=64)


def fake_model(refused=(), answer=lambda request: "Paris"):
    """A stand-in for the language model. Asked to start with a salt, it does, unless the salt is
    in `refused`. Returns (generate, calls): calls lists the requests of every round."""
    calls = []

    def generate(requests):
        calls.append(requests)
        replies = []
        for r in requests:
            content = r["item"]["messages"][-1]["content"]
            salt = content.rsplit("\n", 1)[-1] if ECHO in content else None
            echo = f"{salt}\n" if salt and salt not in refused else ""
            replies.append({"text": echo + answer(r)})
        return replies
    return generate, calls


def run(arm, **kwargs):
    generate, calls = fake_model(**kwargs)
    records = []
    tried, counted = R.run_arm(generate, ITEMS, arm, SCHEMES, 5, 10, 42, 64, records.append)
    return records, calls, tried, counted


def test_fixed_and_fresh_arms():
    fixed, calls, _, _ = run("fixed")
    assert len(fixed) == 5 * 3 * 5  # questions x conditions x samples
    assert {r["key"] for r in fixed} == {42} and {r["salt"] for r in fixed} == {None}
    assert {r["max_tokens"] for r in fixed} == {64}
    assert calls[0][0]["item"] is ITEMS[0]  # the prompt of the main run, unchanged
    assert [r["dup"] for r in fixed if r["id"] == "q0" and r["scheme"] is None and r["sample"] == 0] == [0, 1]

    fresh, _, _, _ = run("fresh")
    assert len(fresh) == 5 * 2 * 5 and None not in {r["scheme"] for r in fresh}  # not drawn without a watermark
    assert sorted({(r["sample"], r["key"]) for r in fresh}) == [(j, 43 + j) for j in range(5)]


def test_salt_arms_use_the_same_salts():
    salts = R.salts_of(ITEMS[1], 42, 10)
    assert len({s[-1] for s in salts}) == 10  # ten salts with different last characters
    of_q1 = lambda records: [(r["scheme"], r["sample"], r["salt"]) for r in records if r["id"] == "q1"]

    prompt_only, calls, _, _ = run("promptsalt")
    assert of_q1(prompt_only) == [(s, j, salts[j]) for s in (None, "SynthID", "GumbelSoft") for j in range(5)]
    for request, r in zip(calls[0], prompt_only):
        content = request["item"]["messages"][-1]["content"]
        assert r["salt"] in content and ECHO not in content  # the salt is shown, the echo is not asked for
    assert {r["answer_text"] for r in prompt_only} == {"Paris"} and not any(r["salt_in_reply"] for r in prompt_only)
    assert {r["max_tokens"] for r in prompt_only} == {64}

    distinct, _, _, _ = run("salted")
    assert of_q1(distinct) == of_q1(prompt_only)  # the two arms differ only in the instruction
    assert {r["answer_text"] for r in distinct} == {"Paris"} and {r["max_tokens"] for r in distinct} == {96}

    identical, _, _, _ = run("samesalt")
    assert {salt for _, _, salt in of_q1(identical)} == {salts[0]} and len(identical) == len(distinct)


def test_prompt_only_salt_in_the_reply_is_recorded():
    leaky, _, _, _ = run("promptsalt", answer=lambda r: r["item"]["messages"][-1]["content"].split("Request ID: ")[1][:9])
    assert all(r["salt_in_reply"] is False for r in leaky)  # 9 characters of the salt are not the salt
    leaky, _, _, _ = run("promptsalt", answer=lambda r: r["item"]["messages"][-1]["content"])
    assert all(r["salt_in_reply"] for r in leaky)


def test_sampling_goes_on_until_m_replies_count_or_the_cap():
    salts = R.salts_of(ITEMS[1], 42, 10)
    records, calls, tried, counted = run("salted", refused={salts[0], salts[2]})
    q1 = [k for k in tried if k[0] == 1]
    assert all(tried[k] == 7 and counted[k] == 5 for k in q1)  # attempts 0 and 2 did not count
    assert all(tried[k] == 5 and counted[k] == 5 for k in tried if k not in q1)
    assert [len(c) for c in calls] == [5 * 3 * 5, 3 * 2]  # the second round asks only what q1 still needs
    used = [r["sample"] for r in records if r["id"] == "q1" and r["scheme"] == "SynthID" and r["answer_text"] is not None]
    assert sorted(used) == [1, 3, 4, 5, 6]
    assert sum(r["answer_text"] is None for r in records) == 3 * 2

    records, _, tried, counted = run("samesalt", refused={salts[0]})  # q1's only salt is never echoed
    assert all(tried[k] == 10 and counted[k] == 0 for k in q1) and max(tried.values()) == 10


def test_file_gets_its_name_only_when_complete(tmp_path):
    path = tmp_path / "model.salted.jsonl.gz"

    def broken(requests):
        raise RuntimeError("the GPU went away")
    with pytest.raises(RuntimeError):
        R.write_arm(path, broken, ITEMS, "salted", SCHEMES, ARGS, {"model": "m"})
    assert not path.exists() and (tmp_path / "model.salted.jsonl.gz.part").exists()

    R.write_arm(path, fake_model()[0], ITEMS, "salted", SCHEMES, ARGS, {"model": "m"})
    assert path.exists() and not (tmp_path / "model.salted.jsonl.gz.part").exists()
    assert len(list(A.lines(path))) == 5 * 3 * 5
    R.write_arm(path, broken, ITEMS, "salted", SCHEMES, ARGS, {"model": "m"})  # exists: skipped, no call
    # so a pilot must not write where the full run looks
    assert R.folder_of(tmp_path, 5) == tmp_path / "limit5" and R.folder_of(tmp_path, None) == tmp_path


def test_scores_from_arm_files(tmp_path, monkeypatch):
    """run_ablation.py's files through score_ablation.py's loading and scoring."""
    salts = R.salts_of(ITEMS[1], 42, 10)
    answer = lambda r: "Paris" if r["scheme"] == "none" or r["key"] != 42 else "Rome"  # wrong under a fixed key
    for arm in R.ARMS:
        generate, _ = fake_model(refused={salts[0]}, answer=answer)
        R.write_arm(tmp_path / f"org__model-1.5.{arm}.jsonl.gz", generate, ITEMS, arm, SCHEMES, ARGS, {"model": "org/model-1.5"})
    originals = {("org/model-1.5", s, f"q{i}", d): ("Paris", 1) for s in SCHEMES for i in range(4) for d in (0, 1)}
    paths = {arm: tmp_path / f"org__model-1.5.{arm}.jsonl.gz" for arm in R.ARMS}
    groups = A.load_samples(paths, originals, 5)
    assert len(groups) == 5 * 3  # the question listed twice is two rows (dup 0 and 1)

    same_text = lambda a, b: np.array([0.0, 0.0, 1.0]) if A.S.same(a, b) else np.array([1.0, 0.0, 0.0])
    monkeypatch.setattr(A.S, "run_nli", lambda pairs, cache: same_text)
    monkeypatch.setattr(A.S, "run_embed", lambda texts, cache: lambda t: np.array([1.0, 0.0] if t == "Paris" else [0.0, 1.0]))
    df = A.score(groups, originals, {"nli": None, "emb": None}).set_index(["scheme", "id", "dup"])

    assert (df["fixed.n"] == 5).all() and (df["salted.n"] == 5).all()
    assert df.loc[("SynthID", "q1", 0), "salted.attempts"] == 6 and df.loc[("SynthID", "q1", 0), "salted.first_ok"] == 4
    assert df.loc[("SynthID", "q1", 0), "samesalt.n"] == 0 and np.isnan(df.loc[("SynthID", "q1", 0), "samesalt.cosine"])
    assert df.loc[("SynthID", "q2", 0), "fixed.em"] == 0 and df.loc[("SynthID", "q2", 0), "fresh.em"] == 1
    assert df.loc[("SynthID", "q2", 0), "fixed.cosine"] == 0 and df.loc[("SynthID", "q2", 0), "fresh.cosine"] == 1
    none = df.loc["none"]
    for name in ("attempts", "n", "em") + A.SCORES:  # without a watermark the fresh arm is the fixed arm
        assert none[f"fresh.{name}"].equals(none[f"fixed.{name}"])
    assert (df["promptsalt.leaks"] == 0).all()

    with pytest.raises(SystemExit):  # a sample whose original response is not in the table
        A.load_samples(paths, {k: v for k, v in originals.items() if k[2] != "q3"}, 5)


def test_auroc_table():
    """Made-up scores: under SynthID the fixed arm says nothing about correctness, the salted arm
    separates right from wrong answers; without a watermark every arm separates them."""
    rows = []
    for scheme in ("none", "SynthID"):
        for i in range(40):
            row = {"model": "m", "scheme": scheme, "id": f"q{i}", "dup": 0, "correct": i % 2}
            for arm in R.ARMS:
                row[f"{arm}.n"] = 5
                for name in A.SCORES:
                    row[f"{arm}.{name}"] = 0.5 if (scheme, arm) == ("SynthID", "fixed") else i % 2 + i / 100
            rows.append(row)
    df = pd.DataFrame(rows)
    df.loc[(df.scheme == "SynthID") & df.id.isin(["q0", "q1", "q2"]), ["salted.n"] + [f"salted.{n}" for n in A.SCORES]] = [3] + [np.nan] * 4

    tab = A.auroc_table(df, 5, n_boot=200).set_index(["scheme", "arm", "scorer", "questions"])
    assert ("none", "fresh", "cosine", "all") not in tab.index
    salted, fixed = tab.loc[("SynthID", "salted", "cosine", "all")], tab.loc[("SynthID", "fixed", "cosine", "all")]
    assert salted["n"] == 37 and salted["auroc"] == 1 and fixed["auroc"] == 0.5
    assert salted["delta"] == 0 and fixed["delta"] == -0.5 and fixed["delta_lo"] <= -0.5 <= fixed["delta_hi"]
    assert salted["gain"] == 0.5 and salted["gain_lo"] <= 0.5 <= salted["gain_hi"] and np.isnan(fixed["gain"])
    assert np.isnan(tab.loc[("none", "salted", "cosine", "all"), "delta"])
    # "complete" leaves the three questions out in every arm and condition
    assert (tab.xs("complete", level="questions")["n"] == 37).all()
    assert tab.loc[("none", "fixed", "cosine", "all"), "n"] == 40


# --- salt length (arms salt<L>) and watermark strength (--params) --------------------------------


def two_letters(text):
    """A stand-in tokenizer: two characters per token."""
    return [text[i:i + 2] for i in range(0, len(text), 2)]


def test_salts_of_an_exact_number_of_tokens():
    for n in (1, 2, 4, 8, 16):
        salts = R.salts_of(ITEMS[1], 42, 10, n, two_letters)
        assert all(len(two_letters(s)) == n and set(s) <= set(R.SALT_LETTERS) for s in salts)
        assert len({two_letters(s)[-1] for s in salts}) == 10  # the ten salts end in different tokens
        assert salts == R.salts_of(ITEMS[1], 42, 10, n, two_letters) != R.salts_of(ITEMS[2], 42, 10, n, two_letters)
    assert R.salt_length("salt16") == 16 and R.salt_length("salted") is None and R.salt_length("salt") is None


def test_a_short_salt_must_be_alone_on_the_first_line():
    assert R.strip_alone("7\n42", "7") == "42" and R.strip_alone(" BK \n\nParis\n", "BK") == "Paris"
    assert R.strip_alone("72", "7") is None and R.strip_alone("BK Paris", "BK") is None
    assert R.strip_alone("Paris\nBK", "BK") is None and R.strip_alone("BK", "BK") == ""


def test_tokens_of_the_echoed_salt():
    assert R.echo_tokens(["BK", "XQ", "\n", "Paris"], "BKXQ") == (2, 1)
    assert R.echo_tokens(["\n", "BK", "\n", "\n", "Par", "is"], "BK") == (1, 2)  # white space before it is not counted
    assert R.echo_tokens(["BK", "<end>"], "BK") == (1, 0)
    assert R.echo_tokens(["Par", "is"], "BK") == (None, None) and R.echo_tokens([], "BK") == (None, None)


def test_salt_length_arm():
    generate, calls = fake_model()
    records = []
    tried, counted = R.run_arm(generate, ITEMS, "salt4", SCHEMES, 5, 10, 42, 64, records.append, encode=two_letters)
    salts = R.salts_of(ITEMS[1], 42, 10, 4, two_letters)
    assert [r["salt"] for r in records if r["id"] == "q1" and r["scheme"] is None] == salts[:5]
    assert {r["max_tokens"] for r in records} == {64 + 4 + 1}  # room for the salt and one line break only
    assert {r["answer_text"] for r in records} == {"Paris"} and set(counted.values()) == {5}
    assert all(request["echo"] == r["salt"] for request, r in zip(calls[0], records))

    # the salt followed by the answer on the same line does not count, and sampling goes on to the cap
    def same_line(requests):
        return [{"text": r["echo"] + " Paris"} for r in requests]
    tried, counted = R.run_arm(same_line, ITEMS[:1], "salt4", ["none"], 5, 10, 42, 64, lambda record: None, encode=two_letters)
    assert tried == {(0, "none"): 10} and counted == {(0, "none"): 0}


def test_strength_settings_and_original_responses(tmp_path):
    params = {"SynthID": {"depth": 10}, "GumbelSoft": {"tau": 0.15}}
    generate, calls = fake_model()
    records = []
    tried, _ = R.run_arm(generate, ITEMS, "orig", ["SynthID", "GumbelSoft"], 5, 10, 42, 64, records.append, params)
    assert len(records) == 5 * 2 and set(tried.values()) == {1}  # one original response per question and watermark
    assert {(r["key"], r["salt"], r["sample"], r["max_tokens"]) for r in records} == {(42, None, 0, 64)}
    assert all(r["params"] == params[r["scheme"]] for r in records)
    assert all(request["params"] == params[request["scheme"]] for request in calls[0])
    plain, _, _, _ = run("fixed")
    assert {json.dumps(r["params"]) for r in plain} == {"{}"}  # the default strength

    name = "strength_GumbelSoft-tau0.15_SynthID-depth10"
    assert R.setting_name(params) == name
    assert R.folder_of(tmp_path, 1000, params) == tmp_path / name / "limit1000" and R.folder_of(tmp_path, None, {}) == tmp_path


def test_detection_file(tmp_path):
    def generate(requests):
        return [{"prompt_ids": list(range(20)), "token_ids": [(7 * i + r["key"]) % 1000 for i in range(60)],
                 "text": "a long answer"} for r in requests]
    path = tmp_path / "m.detect.jsonl.gz"
    R.write_detect(path, generate, ITEMS[:3], SCHEMES, {"SynthID": {"depth": 10}}, 42, 200, {"model": "m"})
    rows = list(A.lines(path))
    assert len(rows) == 3 * 2 and {r["scheme"] for r in rows} == {"SynthID", "GumbelSoft"}  # not without a watermark
    assert all(np.isfinite([r["z"], r["z_wrong_key"]]).all() and r["z"] != r["z_wrong_key"] for r in rows)
    assert {json.dumps(r["params"]) for r in rows} == {'{"depth": 10}', "{}"}
    table = A.detect_table(tmp_path)
    assert list(table.scheme) == ["GumbelSoft", "SynthID"] and (table.answers == 3).all()


def test_scoring_other_arms_with_their_own_original_responses(tmp_path, monkeypatch):
    """A strength folder from run_ablation.py through score_ablation.py's main(): the original
    responses come from the arm "orig", the labels from the folder's own grade file."""
    schemes, arms = ["SynthID", "GumbelSoft"], ["fixed", "fresh", "salted", "salt2"]
    answer = lambda r: "Paris" if r["key"] != 42 or r["echo"] else "Rome"  # wrong under the fixed key without a salt
    for arm in ["orig"] + arms:
        R.write_arm(tmp_path / f"org__m.{arm}.jsonl.gz", fake_model(answer=answer)[0], ITEMS, arm, schemes, ARGS,
                    {"model": "org/m"}, {"SynthID": {"depth": 10}}, two_letters)
    same_text = lambda a, b: np.array([0.0, 0.0, 1.0]) if A.S.same(a, b) else np.array([1.0, 0.0, 0.0])
    monkeypatch.setattr(A.S, "run_nli", lambda pairs, cache: same_text)
    monkeypatch.setattr(A.S, "run_embed", lambda texts, cache: lambda t: np.array([1.0, 0.0] if t == "Paris" else [0.0, 1.0]))
    call = ["--dataset", "made_up", "--dir", str(tmp_path), "--arms", *arms, "--tag", "t", "--n-boot", "50",
            "--contrast", "salted", "fixed", "--contrast", "salt2", "salted"]
    with pytest.raises(SystemExit, match="three steps"):  # the original responses are not exported and labelled yet
        A.main(call)

    items = {(f"q{i}", d): {**ITEMS[i], "answers": ["Rome"]} for i in range(4) for d in (0, 1)}
    monkeypatch.setattr(A.E, "items_by_key", lambda path: items)
    A.main(["--dataset", "made_up", "--dir", str(tmp_path), "--export-originals"])
    text = list(A.lines(tmp_path / "table" / "text.jsonl.gz"))
    assert len(text) == 5 * 2 and {t["response"] for t in text} == {"Rome"} and text[0]["question"] == "Question 0?"
    with gzip.open(tmp_path / "table" / "grades.gemini-3.5-flash-lite.jsonl.gz", "wt") as f:
        for n, t in enumerate(text):  # made-up labels: every second response is correct
            f.write(json.dumps({k: t[k] for k in A.KEY} | {"correct": n % 2}) + "\n")
    A.main(call)

    files = {p.name for p in tmp_path.glob("*.t.*")}
    assert files == {"scores.t.parquet", "arms.t.csv", "auroc.t.csv", "contrasts.t.csv"}  # and no check_main
    df = pd.read_parquet(tmp_path / "scores.t.parquet").set_index(["scheme", "id", "dup"])
    assert len(df) == 5 * 2 and (df["fixed.em"] == 1).all() and (df["salted.em"] == 0).all() and (df["salt2.n"] == 5).all()
    auroc = pd.read_csv(tmp_path / "auroc.t.csv")
    assert set(auroc.arm) == set(arms) and auroc.delta.isna().all()  # no unwatermarked condition in this folder
    contrasts = pd.read_csv(tmp_path / "contrasts.t.csv")
    assert set(zip(contrasts.arm, contrasts.minus)) == {("salted", "fixed"), ("salt2", "salted")}
    similarity = pd.read_csv(tmp_path / "arms.t.csv").groupby("arm").similarity.mean()  # of the samples to "Rome"
    assert similarity["fixed"] == 1 and similarity["salted"] == 0
