"""Confidence scorers that exist only because of the watermark (paper: Sec. 3.3, App. E).

Scorers that work the same with or without a watermark (semantic entropy, P(True), claim
graphs, ...) are in UQLM and LM-Polygraph and are not repeated here. Everything below takes
what `together.generate` returns (a Generation: the drawn tokens and, for every step, the
candidates under the clean distribution p and the watermarked distribution q). All scores are
confidences: higher means "more likely correct".

  provider (key and p)   survival, cs_min, cs_avg, cs_span      counterfactual survival
                         bias, lnsp_centred, ...                bias-centred surprisal
                         leverage, leverage_mean, leverage_min  leverage-aware aggregation
                         invert_kgw                             p from q and the key (KGW)
                         importance_weights, weighted_mean      importance-weighted consistency (KGW)
                         resample_sentence, pcr                 prefix-conditioned claim resampling
  verifier (detector)    dec                                    detection-evidence confidence
  user (text only)       duplicate_rate                         key-reuse probe
                         make_salt, salted, strip_salt          echoed-salt sampling
                         log_odds, antisymmetric_ptrue          antisymmetric P(True)
                         salted_unit_answers, unit_agreement    salted unit-level elicitation
                         faithful_claims                        decomposition faithfulness filter
  post-hoc (F5)          rewrite_fidelity                       rewrite-fidelity gating
  any tier               fit_worst_case                         watermark-aware ensembling

Where a scorer compares two texts it takes that comparison as a function, for example an NLI
entailment probability from UQLM: `entail(premise, hypothesis) -> float in [0, 1]`.
"""
import math
import random
import re
import string

import torch

from . import hashing
from .records import Generation
from .together import generate, token_id

# --- token level: p and q of every step ---------------------------------------------------------


def survival(gen):
    """Counterfactual survival a_j = min(1, p_j(t_j) / q_j(t_j)) of every token: the chance
    that a draw from the clean model, coupled as closely as possible to the watermarked draw,
    gives the same token. Low where the watermark pushed a token through."""
    return [min(1.0, math.exp(s.logp_clean[s.chosen] - s.logp_wm[s.chosen])) for s in gen.steps]


def cs_min(gen):
    return min(survival(gen))


def cs_avg(gen):
    a = survival(gen)
    return sum(a) / len(a)


def cs_span(gen, span):
    """Counterfactual survival of a claim: the product of a_j over its token positions."""
    a = survival(gen)
    return math.prod(a[j] for j in span)


def bias(gen):
    """b_j = sum_v (q_j(v) - p_j(v)) * (-log p_j(v)): how much surprisal under p the watermark
    adds on average at step j, because the token is drawn from q and not from p."""
    return [sum((math.exp(lq) - math.exp(lp)) * -lp for lp, lq in zip(s.logp_clean, s.logp_wm))
            for s in gen.steps]


def _centred(gen):
    """log p_j(t_j) + b_j for every token."""
    return [s.logp_clean[s.chosen] + b for s, b in zip(gen.steps, bias(gen))]


def lnsp_centred(gen):
    """Length-normalised sequence probability with the watermark's expected surprisal removed."""
    c = _centred(gen)
    return min(1.0, math.exp(sum(c) / len(c)))


def sp_centred(gen):
    """Sequence probability, centred in the same way."""
    return min(1.0, math.exp(sum(_centred(gen))))


def mtp_centred(gen):
    """Minimum token probability, centred in the same way."""
    return min(1.0, math.exp(min(_centred(gen))))


def leverage(gen):
    """lambda_j = TV(p_j, q_j): how far the watermark could move step j. 0 where it could not
    (one candidate has all the probability, or the step was left unwatermarked)."""
    return [0.5 * sum(abs(math.exp(lq) - math.exp(lp)) for lp, lq in zip(s.logp_clean, s.logp_wm))
            for s in gen.steps]


def leverage_mean(gen, scores):
    """Mean of the token scores, each weighted by 1 - lambda_j. `scores`: one per token, for
    example the clean token probabilities [exp(lp) for lp in gen.logprobs("clean")]."""
    weights = [1 - lam for lam in leverage(gen)]
    return sum(w * s for w, s in zip(weights, scores)) / sum(weights)


def leverage_min(gen, scores, threshold=0.1):
    """Minimum of the token scores over the steps with lambda_j below `threshold`
    (over all steps if none is below)."""
    kept = [s for s, lam in zip(scores, leverage(gen)) if lam < threshold]
    return min(kept or scores)


# --- KGW only: the key gives the green set, and with it p from q --------------------------------


def green_masks(scheme, key, gen):
    """For every step, which candidates were green (a list of lists of bool). KGW only."""
    h = scheme.context_width
    ids, start = gen.sequence(h)
    masks = []
    for j, step in enumerate(gen.steps):
        window = ids[max(0, start + j - h):start + j]  # what the generator hashed at step j
        seeds = hashing.window_seed(torch.as_tensor(key), torch.tensor([window], dtype=torch.long))
        cand = step.candidate_ids or [token_id(t) for t in step.candidates]
        masks.append(scheme.green(seeds, torch.tensor([cand], dtype=torch.long))[0].tolist())
    return masks


def invert_kgw(logq, green, delta, gamma=0.25):
    """Key-based inversion (Prop. 3): the clean log-probabilities of the returned candidates
    from their watermarked ones. logq: log q of the candidates (they need not sum to 1: with
    only the top K returned, the missing mass is taken to be green in the share gamma).
    green: one bool per candidate. Returns log p, renormalised over the candidates."""
    q = [math.exp(l) for l in logq]
    tail = max(0.0, 1.0 - sum(q))
    q_green = sum(x for x, g in zip(q, green) if g) + gamma * tail
    inv_z = 1.0 - (1.0 - math.exp(-delta)) * q_green  # = 1 / Z_j
    p = [x * math.exp(-delta * g) / inv_z for x, g in zip(q, green)]
    total = sum(p)
    return [math.log(x / total) if x > 0 else -math.inf for x in p]


def importance_weights(gens, tau=10.0):
    """Weights that make samples drawn under KGW count as samples from the clean model:
    w = p(sample) / q(sample), cut off at `tau`, normalised to sum to 1. Use them wherever a
    consistency scorer averages over the samples (`weighted_mean`), or sum them per cluster
    for semantic entropy. Not valid for DiPmark, Gumbel or SynthID, whose q can be 0 where p
    is not."""
    w = [min(tau, math.exp(sum(g.logprobs("clean")) - sum(g.logprobs("wm")))) for g in gens]
    total = sum(w)
    return [x / total for x in w]


def effective_sample_size(weights):
    """1 / sum w^2: how many equally weighted samples the weighted ones are worth."""
    return 1.0 / sum(w * w for w in weights)


def weighted_mean(values, weights):
    """For example values[i] = (entail(y, sample_i) + entail(sample_i, y)) / 2."""
    return sum(v * w for v, w in zip(values, weights))


# --- verifier: the detector as a confidence -----------------------------------------------------


def dec(scheme, key, gen, span=None):
    """Detection-evidence confidence Phi(-z) of the tokens at the positions `span` (default:
    all). Strong watermark evidence means that the model had many alternatives there, so the
    confidence is low. gen: a Generation (or, for Together, the list Generation.tokens).
    Tokens that the detector leaves out (repeated contexts) do not count; with no token left
    the result is 0.5. Needs the key (that is, the detector), but no probabilities."""
    if not isinstance(gen, Generation):
        gen = Generation("", list(gen), "")
    ids, start = gen.sequence(scheme.context_width)
    e, keep = scheme.token_evidence(key, ids, prompt_len=start)
    if span is not None:
        inside = torch.zeros(len(keep), dtype=torch.bool)
        inside[list(span)] = True
        keep = keep & inside
    n = int(keep.sum())
    if n == 0:
        return 0.5
    mean, variance = scheme.null()
    z = (e[keep].sum().item() - mean * n) / math.sqrt(variance * n)
    return 0.5 * math.erfc(z / math.sqrt(2))  # Phi(-z)


# --- user: text only ----------------------------------------------------------------------------


def duplicate_rate(texts):
    """Key-reuse probe: the share of pairs of answers to one prompt that are exactly equal.
    Near 1 for long answers means a keyed sampler that reuses its key (Gumbel), and then
    agreement between repeated answers says nothing about confidence."""
    pairs = [(a, b) for i, a in enumerate(texts) for b in texts[i + 1:]]
    return sum(a == b for a, b in pairs) / len(pairs)


SALT_ALPHABET = string.ascii_uppercase + string.digits


def make_salt(rng=random, groups=6, used=None, final_token=None, tries=10_000):
    """A random code such as "K7QD-M2XA-...": at least `groups` tokens (use at least as many
    groups as the largest context width in question).

    Algorithm 1 needs the salts of one prompt to end in pairwise distinct tokens, including
    the salts of discarded attempts. Pass the same set `used` to every call for one prompt:
    the salt is redrawn until final_token(salt) is not in `used`, and is then added to it.
    The default final_token is the last character. Distinct last characters imply distinct
    final tokens under any tokenizer (a token that ends the salt ends with its last character),
    which allows up to 36 salts per prompt; pass the generator's tokenizer, e.g.
    lambda s: tok.encode(s, add_special_tokens=False)[-1], for a finer check.
    The first draw is the same as without `used`, so salts that did not clash are unchanged."""
    def draw():
        return "-".join("".join(rng.choices(SALT_ALPHABET, k=4)) for _ in range(groups))
    if used is None:
        return draw()
    final_token = final_token or (lambda s: s[-1])
    for _ in range(tries):
        salt = draw()
        token = final_token(salt)
        if token not in used:
            used.add(token)
            return salt
    raise RuntimeError(f"no salt with an unused final token after {tries} draws ({len(used)} used)")


def salted(question, salt):
    """Echoed-salt sampling: the user message that makes the model start its answer with
    `salt`. The salt then sits in the context that seeds the first answer tokens, so samples
    with different salts get independent watermark randomness there (Prop. 2)."""
    return (f"{question}\n\nBegin your reply with exactly this code on a line of its own, then give "
            f"your answer on the next line:\n{salt}")


def salted_per_sentence(question, salts):
    """Per-sentence echoed salts for long-form answers: the user message that makes the model
    put the next code from `salts` on a line of its own before every sentence. Each sentence's
    first tokens are then seeded by a fresh salt, not only the answer's opening tokens."""
    codes = "\n".join(salts)
    return (f"{question}\n\nWrite your answer one sentence per line. Before each sentence, write the next "
            f"unused code from the list below on a line of its own, then the sentence on the next line. "
            f"Use the codes in the order given, one code per sentence, and never repeat a code. "
            f"The codes do not count toward the requested length, and you do not have to use all of "
            f"them: stop as soon as the answer is complete.\nCodes:\n{codes}")


def strip_salts(text, salts, allow_preamble=False):
    """(answer, number of salts echoed) for a per-sentence salted reply: the sentences joined
    with single spaces, without the codes. The answer is None if the reply does not start with
    salts[0], or if any listed code appears out of order (such a sample is not decorrelated).
    allow_preamble=True accepts text before salts[0] (e.g. "Certainly! Here is a bio:") and drops
    it: every kept sentence still follows its own salt."""
    text = text.lstrip()
    if allow_preamble and salts[0] in text:
        preamble = text[:text.index(salts[0])]
        if not any(s in preamble for s in salts):
            text = text[len(preamble):]
    if not text.startswith(salts[0]):
        return None, 0
    sentences, used, pos = [], 0, 0
    while used < len(salts) and text.startswith(salts[used], pos):
        pos += len(salts[used])
        used += 1
        nxt = text.find(salts[used], pos) if used < len(salts) else -1
        end = nxt if nxt >= 0 else len(text)
        sentences.append(text[pos:end].strip())
        pos = end
    answer = " ".join(s for s in sentences if s)
    if any(s in answer for s in salts):
        return None, used
    return answer, used


def strip_salt(text, salt):
    """The answer without the echoed salt, or None if the model did not start with the salt
    (such a sample is not decorrelated and should be dropped)."""
    text = text.lstrip()
    return text[len(salt):].lstrip() if text.startswith(salt) else None


def log_odds(step, yes="True", no="False"):
    """Log-odds of the verdict `yes` against `no` at one generated step, under the distribution
    a user of a watermarked API would see (q). Variants with a leading space or other case
    count as the same verdict. step: gen.steps[0] of a verdict call."""
    def mass(word):
        total = sum(math.exp(lq) for t, lq in zip(step.candidates, step.logp_wm)
                    if t.strip().lower() == word.lower())
        return max(total, 1e-12)
    return math.log(mass(yes)) - math.log(mass(no))


def antisymmetric_ptrue(log_odds_correct, log_odds_incorrect):
    """Antisymmetric P(True). Ask twice with the same ending of the prompt: "Is the answer
    correct? True or False" and "Is the answer incorrect? True or False", and pass the log-odds
    of "True" from each. KGW shifts both by the same amount, which cancels in the difference."""
    return 1.0 / (1.0 + math.exp(-0.5 * (log_odds_correct - log_odds_incorrect)))


# --- claim level --------------------------------------------------------------------------------

SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s|\n")


def resample_sentence(lm, prompt, prefix, m=5, max_new_tokens=60, **kwargs):
    """m clean continuations of `prompt + prefix`, each cut at the end of its first sentence.
    prefix: the delivered answer up to the sentence that contains the claim."""
    out = []
    for _ in range(m):
        text = generate(lm, prompt + prefix, None, max_new_tokens=max_new_tokens, **kwargs).text
        end = SENTENCE_END.search(text.lstrip() + " ")
        out.append(text.strip()[:end.end()].strip() if end else text.strip())
    return out


def pcr(resampled, claim, entail):
    """Prefix-conditioned claim resampling: the mean probability that a resampled sentence
    entails the claim. resampled: from `resample_sentence`, shared by the claims of a sentence."""
    return sum(entail(r, claim) for r in resampled) / len(resampled)


def rewrite_fidelity(draft_confidence, claim, draft_claim, entail):
    """Rewrite-fidelity gating for post-hoc watermarks: the confidence of the matched claim of
    the clean draft, scaled by how well the delivered claim and the draft claim entail each
    other. A delivered claim without a match (draft_claim None) gets 0."""
    if draft_claim is None:
        return 0.0
    return draft_confidence * 0.5 * (entail(claim, draft_claim) + entail(draft_claim, claim))


def salted_unit_answers(answer, question, m=5, rng=random, groups=6):
    """Salted unit-level elicitation, sampling step. `question`: a question whose answer is a
    claim's content (written by an auxiliary model). `answer(user_message) -> str`: one call
    to the watermarked generator, for example
        lambda msg: generate(lm, lm.chat_prompt([{"role": "user", "content": msg}]), scheme, key).text
    Each of the m calls gets its own echoed salt and a short-answer instruction, so the answer
    falls within the first tokens after the salt (Prop. 2). Returns the answers with the salt
    removed; calls whose reply did not start with the salt are dropped."""
    out, used = [], set()
    for _ in range(m):
        salt = make_salt(rng, groups, used=used)
        reply = answer(salted(f"{question}\nAnswer in a few words.", salt))
        stripped = strip_salt(reply, salt)
        if stripped is not None:
            out.append(stripped)
    return out


def unit_agreement(claim, answers, agree):
    """Claim confidence from the salted answers: the mean of agree(claim, answer), for
    example a bidirectional entailment probability. 0.5 if no answer survived."""
    return sum(agree(claim, a) for a in answers) / len(answers) if answers else 0.5


def faithful_claims(response, claims, entail, threshold=0.5):
    """Decomposition faithfulness filter, for when the decomposer is itself watermarked: keep
    the claims that the response entails. Returns (kept claims, number discarded)."""
    kept = [c for c in claims if entail(response, c) >= threshold]
    return kept, len(claims) - len(kept)


# --- ensembling ---------------------------------------------------------------------------------


def fit_worst_case(features, labels, groups, steps=2000, lr=0.05, l2=1e-3, eta=0.1):
    """Watermark-aware ensembling: a logistic regression over scorer values that minimises the
    worst loss over watermark conditions (group DRO, Sagawa et al. 2020), for a user who does
    not know which scheme is active. features: (n, k) scores in [0, 1], plus any watermark
    covariates the tier permits; labels: (n,) 1 = correct; groups: (n,) condition index (for
    example 0 = none, 1 = KGW, ...). Returns a function features -> confidence in (0, 1).
    With one group this is ordinary logistic regression."""
    x = torch.as_tensor(features, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.float64)
    g = torch.as_tensor(groups, dtype=torch.long)
    ids = g.unique()
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    xs = (x - mean) / std
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    q = torch.full((len(ids),), 1.0 / len(ids), dtype=torch.float64)  # weights of the groups
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(xs @ w + b, y, reduction="none")
        group_loss = torch.stack([loss[g == i].mean() for i in ids])
        with torch.no_grad():  # exponentiated-gradient step towards the worst group
            q = q * torch.exp(eta * group_loss)
            q = q / q.sum()
        opt.zero_grad()
        ((q * group_loss).sum() + l2 * (w ** 2).sum()).backward()
        opt.step()
    w, b = w.detach(), b.detach()
    return lambda f: torch.sigmoid(((torch.as_tensor(f, dtype=torch.float64) - mean) / std) @ w + b)
