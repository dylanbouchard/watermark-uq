"""Tests for src/watermarking/scorers.py. No network.
Run from the repository root:  python -m pytest tests"""
import math
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_together import FakeLM  # noqa: E402
from watermarking import KGW, DiPmark, Gumbel, GumbelSoft, SynthID  # noqa: E402
from watermarking import scorers as S  # noqa: E402
from watermarking.together import Generation, Step, detect, generate, generate_many  # noqa: E402


def name(scheme):
    return type(scheme).__name__


def log(*p):
    return [math.log(x) if x > 0 else -math.inf for x in p]


def toy():
    """Two steps with known p and q. Step 1: the watermark pushed the unlikely token through."""
    return Generation("ab", ["a", "b"], "length", [
        Step(["x", "a"], log(0.8, 0.2), log(0.4, 0.6), chosen=1, watermarked=True),
        Step(["b", "y"], log(0.9, 0.1), log(0.9, 0.1), chosen=0, watermarked=True)])


def test_counterfactual_survival():
    gen = toy()
    assert S.survival(gen) == pytest.approx([0.2 / 0.6, 1.0])
    assert S.cs_min(gen) == pytest.approx(1 / 3) and S.cs_avg(gen) == pytest.approx(2 / 3)
    assert S.cs_span(gen, [0, 1]) == pytest.approx(1 / 3) and S.cs_span(gen, [1]) == 1.0
    # A token whose probability the watermark lowered counts as fully surviving.
    assert S.survival(Generation("x", ["x"], "length", [Step(["x", "a"], log(0.8, 0.2), log(0.4, 0.6), 0, True)])) == [1.0]


def test_survival_under_kgw_is_1_for_red_and_z_over_e_delta_for_green():
    scheme = KGW(delta=2.0)
    gen = generate(FakeLM(), "prompt", scheme, key=3, max_new_tokens=80)
    for a, step, green in zip(S.survival(gen), gen.steps, S.green_masks(scheme, 3, gen)):
        pi = sum(math.exp(lp) for lp, g in zip(step.logp_clean, green) if g)
        z = 1 + (math.exp(2.0) - 1) * pi
        assert a == pytest.approx(min(1.0, z * math.exp(-2.0)) if green[step.chosen] else 1.0, abs=1e-4)


def test_without_a_watermark_every_scorer_reduces_to_its_plain_form():
    gen = generate(FakeLM(), "prompt", None, max_new_tokens=40)
    logp = gen.logprobs("clean")
    probs = [math.exp(lp) for lp in logp]
    assert S.cs_min(gen) == 1.0 and S.bias(gen) == [0.0] * 40 and S.leverage(gen) == [0.0] * 40
    assert S.lnsp_centred(gen) == pytest.approx(math.exp(sum(logp) / 40))
    assert S.sp_centred(gen) == pytest.approx(math.exp(sum(logp)))
    assert S.mtp_centred(gen) == pytest.approx(min(probs))
    assert S.leverage_mean(gen, probs) == pytest.approx(sum(probs) / 40)
    assert S.leverage_min(gen, probs) == pytest.approx(min(probs))
    assert S.importance_weights([gen, gen]) == [0.5, 0.5]


def test_bias_and_leverage():
    gen = toy()
    b0 = (0.4 - 0.8) * -math.log(0.8) + (0.6 - 0.2) * -math.log(0.2)
    assert S.bias(gen) == pytest.approx([b0, 0.0]) and S.leverage(gen) == pytest.approx([0.4, 0.0])
    assert S.lnsp_centred(gen) == pytest.approx(math.exp((math.log(0.2) + b0 + math.log(0.9)) / 2))
    assert S.leverage_mean(gen, [0.2, 0.9]) == pytest.approx((0.6 * 0.2 + 1.0 * 0.9) / 1.6)
    assert S.leverage_min(gen, [0.2, 0.9]) == 0.9      # the forced token is left out
    assert S.leverage_min(gen, [0.2, 0.9], threshold=0.0) == 0.2  # nothing below: all steps


def test_bias_is_the_expected_extra_surprisal():
    """Averaged over draws from q, centred surprisal equals the entropy of p step by step."""
    step = Step(["a", "b", "c"], log(0.6, 0.3, 0.1), log(0.2, 0.3, 0.5), 0, True)
    b = S.bias(Generation("", [], "length", [step]))[0]
    expected_surprisal = sum(q * -lp for q, lp in zip([0.2, 0.3, 0.5], step.logp_clean))
    entropy = sum(p * -lp for p, lp in zip([0.6, 0.3, 0.1], step.logp_clean))
    assert expected_surprisal - b == pytest.approx(entropy)


def test_inversion_recovers_the_clean_distribution_under_kgw():
    scheme = KGW(delta=2.0)
    gen = generate(FakeLM(), "prompt", scheme, key=7, max_new_tokens=30)
    for step, green in zip(gen.steps, S.green_masks(scheme, 7, gen)):
        assert green[step.chosen] in (True, False)
        assert S.invert_kgw(step.logp_wm, green, delta=2.0) == pytest.approx(step.logp_clean, abs=1e-4)
    # Only the top 2 of 3 returned (p = 0.5 green, 0.3 and 0.2 red); the hidden mass is
    # taken to be green in the share gamma.
    green, delta = [True, False, False], 1.0
    z = 1 + (math.e - 1) * 0.5
    q = [0.5 * math.e / z, 0.3 / z, 0.2 / z]
    got = S.invert_kgw(log(*q[:2]), green[:2], delta, gamma=0.0)  # gamma=0: the hidden token is red, as it is
    assert [math.exp(x) for x in got] == pytest.approx([0.5 / 0.8, 0.3 / 0.8])


def test_green_masks_agree_with_the_detector():
    scheme = KGW()
    gen = generate(FakeLM(), "prompt", scheme, key=5, max_new_tokens=100)
    hits = [green[step.chosen] for step, green in zip(gen.steps, S.green_masks(scheme, 5, gen))]
    e, keep = scheme.token_evidence(5, [0] + [S.token_id(t) for t in gen.tokens], prompt_len=1)
    assert e.tolist() == [float(x) for x in hits]


def test_importance_weights_recover_clean_frequencies_under_kgw():
    lm, n = FakeLM(), 3000
    candidates = lm.next_token("prompt")
    gens = generate_many(lm, ["prompt"] * n, KGW(), keys=list(range(n)), max_new_tokens=1, workers=1)
    weights = S.importance_weights(gens, tau=1e9)
    for token, logp in candidates[:4]:
        estimate = S.weighted_mean([g.tokens[0] == token for g in gens], weights)
        p = math.exp(logp)
        assert abs(estimate - p) < 6 * math.sqrt(p * (1 - p) / n)
    assert sum(weights) == pytest.approx(1.0) and 1 < S.effective_sample_size(weights) <= n
    # Truncation: raw weights 4 and 0.5, cut off at 2.
    one = lambda p, q: Generation("", ["a"], "length", [Step(["a", "b"], log(p, 1 - p), log(q, 1 - q), 0, True)])  # noqa: E731
    assert S.importance_weights([one(0.8, 0.2), one(0.4, 0.8)], tau=2.0) == pytest.approx([2 / 2.5, 0.5 / 2.5])
    assert S.effective_sample_size([0.5, 0.5]) == 2.0 and S.effective_sample_size([1.0, 0.0]) == 1.0


@pytest.mark.parametrize("scheme", [KGW(), Gumbel(), GumbelSoft(), SynthID(), DiPmark()], ids=name)
def test_token_evidence_adds_up_to_the_detectors_z(scheme):
    gen = generate(FakeLM(), "prompt", scheme, key=42, max_new_tokens=150)
    h = scheme.context_width
    e, keep = scheme.token_evidence(42, [0] * h + [S.token_id(t) for t in gen.tokens], prompt_len=h)
    mean, variance = scheme.null()
    n = int(keep.sum())
    z = (e[keep].sum().item() - mean * n) / math.sqrt(variance * n)
    result = detect(scheme, 42, gen.tokens)
    assert n == result["n"] and z == pytest.approx(result["z"], abs=1e-4)
    assert S.dec(scheme, 42, gen.tokens) == pytest.approx(0.5 * math.erfc(z / math.sqrt(2)), abs=1e-9)


@pytest.mark.parametrize("scheme", [KGW(), Gumbel(), GumbelSoft(), SynthID(), DiPmark()], ids=name)
def test_evidence_has_the_stated_mean_and_variance_without_the_key(scheme):
    torch.manual_seed(0)
    tokens = torch.randint(0, 2**32, (20_000 + scheme.context_width,)).tolist()
    e, keep = scheme.token_evidence(1, tokens)
    mean, variance = scheme.null()
    assert e.mean().item() == pytest.approx(mean, abs=0.03) and e.var().item() == pytest.approx(variance, rel=0.06)


@pytest.mark.parametrize("scheme", [KGW(), Gumbel(), GumbelSoft(), SynthID(), DiPmark()], ids=name)
def test_dec_is_low_where_the_model_had_a_choice(scheme):
    lm = FakeLM()
    marked = generate(lm, "prompt", scheme, key=42, max_new_tokens=200)
    plain = generate(lm, "prompt", None, max_new_tokens=200)
    assert S.dec(scheme, 42, marked.tokens) < 0.001      # high-entropy text: strong evidence
    assert 0.0005 < S.dec(scheme, 42, plain.tokens) < 0.9995  # no watermark: no evidence
    assert S.dec(scheme, 42, marked.tokens, span=range(0, 100)) < 0.05
    assert S.dec(scheme, 42, marked.tokens, span=[]) == 0.5
    # A model without choice leaves no evidence, whatever the scheme does.
    class Sure:
        top_k, stop = 20, set()

        def next_token(self, prompt):
            return [(f" t{len(prompt) % 97}", 0.0)]
    assert S.dec(scheme, 42, generate(Sure(), "p", scheme, key=42, max_new_tokens=150).tokens) > 0.0005


def test_key_reuse_probe():
    lm = FakeLM()
    same = [g.text for g in generate_many(lm, ["prompt"] * 4, Gumbel(), keys=9, max_new_tokens=40, workers=1)]
    fresh = [g.text for g in generate_many(lm, ["prompt"] * 4, Gumbel(), keys=[1, 2, 3, 4], max_new_tokens=40, workers=1)]
    assert S.duplicate_rate(same) == 1.0 and S.duplicate_rate(fresh) == 0.0
    assert S.duplicate_rate(["a", "a", "b"]) == pytest.approx(1 / 3)


def test_echoed_salts():
    a, b = S.make_salt(random.Random(0)), S.make_salt(random.Random(1))
    assert a != b and len(a.split("-")) == 6 and a.split("-")[-1] != b.split("-")[-1]
    assert a in S.salted("Who wrote Middlemarch?", a)
    assert S.strip_salt(f"{a}\nGeorge Eliot", a) == "George Eliot"
    assert S.strip_salt(f"\n {a} George Eliot", a) == "George Eliot"
    assert S.strip_salt("George Eliot", a) is None


def test_salts_of_one_prompt_end_in_distinct_tokens():
    rng, used = random.Random(0), set()
    salts = [S.make_salt(rng, used=used) for _ in range(36)]
    assert len({s[-1] for s in salts}) == 36 and used == set(S.SALT_ALPHABET)
    with pytest.raises(RuntimeError):
        S.make_salt(rng, used=used, tries=50)
    # the first draw does not change, so salts that did not clash are reproduced
    assert S.make_salt(random.Random(3), used=set()) == S.make_salt(random.Random(3))
    # a tokenizer-based check
    used = {"N"}
    s = S.make_salt(random.Random(1), used=used, final_token=lambda s: s[-2:])
    assert s[-2:] in used


def test_different_salts_decorrelate_gumbel_with_one_key():
    """Prop. 2: a different salt in front of the answer gives a different first answer token
    under one key, where the same salt gives the same one."""
    class AfterSalt:  # the model's distribution after the salt does not depend on the salt
        top_k, stop = 20, set()

        def next_token(self, prompt):
            return FakeLM().next_token("after the salt")

    def first_answer_token(salt_tokens):
        lm, scheme, ids = AfterSalt(), Gumbel(), [S.token_id(t) for t in salt_tokens]
        seeds = scheme.seeds(1, torch.tensor([ids[-4:]]))
        cands = lm.next_token("")
        logp = torch.tensor([[lp for _, lp in cands]])
        marked = scheme.reweight(logp, torch.tensor([[S.token_id(t) for t, _ in cands]]), seeds)
        return cands[marked.argmax().item()][0]

    salts = [[f"s{i}{j}" for j in range(4)] for i in range(40)]
    assert first_answer_token(salts[0]) == first_answer_token(salts[0])
    assert len({first_answer_token(s) for s in salts}) > 5


def test_antisymmetric_ptrue_cancels_the_kgw_shift():
    step = Step([" True", "False", "true", "Maybe"], log(0.5, 0.2, 0.1, 0.2), log(0.5, 0.2, 0.1, 0.2), 0, True)
    assert S.log_odds(step) == pytest.approx(math.log(0.6 / 0.2))
    clean = 1.3  # the model's log-odds that the answer is correct
    for shift in (-2.0, 0.0, 2.0):  # delta * (g(True) - g(False)), the same in both calls
        assert S.antisymmetric_ptrue(clean + shift, -clean + shift) == pytest.approx(1 / (1 + math.exp(-clean)))


def test_sentence_resampling_and_pcr():
    class Writer:
        top_k, stop = 20, set()

        def next_token(self, prompt):
            rest = " She wrote Middlemarch. And more"[len(prompt) - len("P:Eliot was English."):]
            return [(rest[:4], 0.0)] if rest else [(" x", 0.0)]

    sentences = S.resample_sentence(Writer(), "P:", "Eliot was English.", m=3, max_new_tokens=12)
    assert sentences == ["She wrote Middlemarch."] * 3
    entail = lambda premise, hypothesis: float("Middlemarch" in premise and "Middlemarch" in hypothesis)  # noqa: E731
    assert S.pcr(sentences, "Eliot wrote Middlemarch", entail) == 1.0
    assert S.pcr(sentences + ["She wrote Emma."], "Eliot wrote Middlemarch", entail) == 0.75


def test_rewrite_fidelity():
    entail = lambda a, b: {("c", "c0"): 0.9, ("c0", "c"): 0.7}[(a, b)]  # noqa: E731
    assert S.rewrite_fidelity(0.8, "c", "c0", entail) == pytest.approx(0.8 * 0.8)
    assert S.rewrite_fidelity(0.8, "new claim", None, entail) == 0.0


def test_salted_unit_elicitation():
    seen = []

    def answer(message):
        seen.append(message)
        salt = message.strip().splitlines()[-1]
        return "no salt here" if len(seen) == 3 else f"{salt}\nGeorge Eliot"

    answers = S.salted_unit_answers(answer, "Who wrote Middlemarch?", m=4, rng=random.Random(0))
    assert answers == ["George Eliot"] * 3 and len(set(seen)) == 4  # a new salt per call
    agree = lambda claim, a: float(a in claim)  # noqa: E731
    assert S.unit_agreement("Middlemarch is by George Eliot", answers + ["Dickens"], agree) == 0.75
    assert S.unit_agreement("x", [], agree) == 0.5


def test_faithfulness_filter():
    entail = lambda r, c: float(c in r)  # noqa: E731
    assert S.faithful_claims("Eliot wrote Middlemarch in 1871.", ["Eliot wrote Middlemarch", "Eliot was French"], entail) == (
        ["Eliot wrote Middlemarch"], 1)


def test_worst_case_ensemble_protects_the_worst_condition():
    """Feature 0 predicts correctness in both conditions; feature 1 only in the larger one and
    the reverse in the smaller one. The worst-case fit leans on feature 0."""
    gen = torch.Generator().manual_seed(0)
    n0, n1 = 2000, 300
    y = (torch.rand(n0 + n1, generator=gen) < 0.5).double()
    g = torch.cat([torch.zeros(n0), torch.ones(n1)]).long()
    f0 = (y + 0.8 * torch.randn(n0 + n1, generator=gen)).clamp(-2, 3)
    sign = torch.where(g == 0, 1.0, -1.0).double()
    f1 = sign * (y - 0.5) * 2 + 0.3 * torch.randn(n0 + n1, generator=gen)
    x = torch.stack([f0, f1], 1)

    def worst_auc(model):
        out = model(x)
        aucs = []
        for i in (0, 1):
            s, l = out[g == i], y[g == i]
            pos, neg = s[l == 1], s[l == 0]
            aucs.append((pos[:, None] > neg[None, :]).double().mean().item())
        return min(aucs)

    plain = S.fit_worst_case(x, y, torch.zeros_like(g), steps=500)
    robust = S.fit_worst_case(x, y, g, steps=500)
    assert worst_auc(robust) > worst_auc(plain) + 0.1 and worst_auc(robust) > 0.7
    assert ((robust(x) > 0) & (robust(x) < 1)).all()
