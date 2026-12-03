"""The four watermarks.

Every scheme does the same job at each generation step: it gets the top-k candidate tokens with
their log-probabilities plus one seed per sequence (hashing.window_seed), and returns new
log-probabilities for those candidates. The sampler then draws the next token from them.
Detection needs only the key and the token ids, never the model.

  KGW      adds a bonus to a keyed "green" part of the vocabulary    biased
  Gumbel   picks the token with the keyed Gumbel-max trick           unbiased
  SynthID  runs a keyed knock-out tournament between tokens          unbiased
  DiPmark  moves probability to the end of a keyed token order       unbiased

Unbiased: averaged over random keys, the new distribution equals the model's own. For any one
key and context it is still a different distribution.
"""
import math

import torch

from . import hashing


def ztest(hits, n, rate):
    """One-sided z-test: are there more hits in n trials than the chance `rate` predicts?
    Returns (z, p-value)."""
    z = (hits - rate * n) / math.sqrt(n * rate * (1 - rate))
    return z, 0.5 * math.erfc(z / math.sqrt(2))


class Scheme:
    """Base class. A scheme implements `reweight` (generation) and `test` (detection)."""

    context_width = 1     # how many previous tokens feed the seed
    skip_repeats = False  # if True, a context that already occurred is left unwatermarked

    def seeds(self, key, input_ids):
        """One seed per row of input_ids (B, T), from the key and the last context_width tokens."""
        key = torch.as_tensor(key, device=input_ids.device)
        return hashing.window_seed(key, input_ids[:, -self.context_width:])

    def reweight(self, logp, ids, seeds):
        """logp, ids: (B, k) log-probabilities and token ids of the candidates; seeds: (B,).
        Returns the watermarked log-probabilities (B, k)."""
        raise NotImplementedError

    def test(self, seeds, tokens):
        """seeds: (n,), one per scored token; tokens: (n, 1), the scored tokens.
        Returns (z, p-value); a large z means watermarked."""
        raise NotImplementedError

    def null(self):
        """(mean, variance) of one token's evidence in text written without the key."""
        raise NotImplementedError

    def evidence(self, seeds, tokens):
        """The evidence e of each token, shape (n,): what `test` adds up. Same arguments."""
        raise NotImplementedError

    def token_evidence(self, key, tokens, prompt_len=0):
        """Per-token view of `detect`: (e, keep), one entry for every token from position
        max(prompt_len, context_width) on. keep is False where `detect` leaves the token out
        (a repeated context, or a repeated context + token pair)."""
        tokens = torch.as_tensor(tokens, dtype=torch.long).cpu()
        h = self.context_width
        first = max(prompt_len, h)
        if len(tokens) <= first:
            return torch.empty(0, dtype=torch.float64), torch.empty(0, dtype=torch.bool)
        grams = tokens.unfold(0, h + 1, 1)[first - h:]
        seen, keep = set(), []
        for gram in grams.tolist():
            item = tuple(gram[:h] if self.skip_repeats else gram)
            keep.append(item not in seen)
            seen.add(item)
        seeds = hashing.window_seed(torch.as_tensor(key), grams[:, :h])
        return self.evidence(seeds, grams[:, h:]).double(), torch.tensor(keep)

    def detect(self, key, tokens, prompt_len=0):
        """Test a 1-D sequence of token ids for the watermark of `key`. The first prompt_len
        tokens only serve as context. Returns {"z", "p", "n"}: a large z and a small p mean
        "watermarked"; n is the number of tokens scored."""
        tokens = torch.as_tensor(tokens, dtype=torch.long).cpu()
        h = self.context_width
        first = max(prompt_len, h)  # the first h tokens have no full context
        if len(tokens) <= first:
            return {"z": math.nan, "p": math.nan, "n": 0}
        grams = tokens.unfold(0, h + 1, 1)[first - h:]  # each scored token after its h context tokens
        # Repeated text is not new evidence, so a context + token pair is scored only once
        # (otherwise repetitive text raises false alarms). Schemes that skip repeated contexts
        # when generating score a context only once.
        seen, keep = set(), []
        for gram in grams.tolist():
            item = tuple(gram[:h] if self.skip_repeats else gram)
            keep.append(item not in seen)
            seen.add(item)
        grams = grams[torch.tensor(keep)]
        seeds = hashing.window_seed(torch.as_tensor(key), grams[:, :h])
        z, p = self.test(seeds, grams[:, h:])
        return {"z": z, "p": p, "n": len(grams)}


class KGW(Scheme):
    """Kirchenbauer et al. 2023. The context marks a fraction `gamma` of the vocabulary as
    "green", and every green token gets `delta` added to its log-probability.
    Detection: watermarked text has more green tokens than the fraction gamma expected by chance.
    Biased: the distribution changes even on average over keys."""

    def __init__(self, gamma=0.25, delta=2.0, context_width=1):
        self.gamma, self.delta, self.context_width = gamma, delta, context_width

    def green(self, seeds, ids):
        return hashing.token_hash(seeds, ids) < int(self.gamma * 2**32)

    def reweight(self, logp, ids, seeds):
        return torch.log_softmax(logp + self.delta * self.green(seeds, ids), dim=-1)

    def test(self, seeds, tokens):
        green = self.green(seeds, tokens)
        return ztest(green.sum().item(), green.numel(), self.gamma)

    def null(self):
        return self.gamma, self.gamma * (1 - self.gamma)

    def evidence(self, seeds, tokens):
        return self.green(seeds, tokens)[:, 0].float()


class Gumbel(Scheme):
    """Aaronson 2022 (also called EXP). Every candidate gets a keyed uniform number r, and the
    token with the largest log p - log(-log r) is chosen. Over random keys this is an exact
    sample from p (the Gumbel-max trick), so it is unbiased. For one key and context the choice
    is fixed, so the returned distribution puts all its mass on a single token.
    Detection: the chosen tokens have r close to 1."""

    def __init__(self, context_width=4):
        self.context_width = context_width

    def uniforms(self, seeds, ids):
        return hashing.to_uniform(hashing.token_hash(seeds, ids))

    def reweight(self, logp, ids, seeds):
        gumbel = -torch.log(-torch.log(self.uniforms(seeds, ids)))
        winner = (logp + gumbel).argmax(-1, keepdim=True)
        return torch.full_like(logp, -math.inf).scatter(-1, winner, 0.0)

    def test(self, seeds, tokens):
        # Without the watermark -log(1 - r) is Exponential(1), so its sum over n tokens is
        # Gamma(n, 1). Watermarked text gives a larger sum. p is exact; z is the usual
        # normal approximation, for comparison with the other schemes.
        n = tokens.numel()
        total = -torch.log1p(-self.uniforms(seeds, tokens)).double().sum()
        p = torch.special.gammaincc(torch.tensor(n, dtype=torch.float64), total).item()
        return (total.item() - n) / math.sqrt(n), p

    def null(self):
        return 1.0, 1.0

    def evidence(self, seeds, tokens):
        return -torch.log1p(-self.uniforms(seeds, tokens)[:, 0].double())


class GumbelSoft(Scheme):
    """Fu et al. 2024 (ACL), the softmax variant of their Logits-Addition watermark. Every
    candidate gets keyed Gumbel noise g = -log(-log r), as in Gumbel, but instead of taking the
    argmax of log p + g the token is drawn from softmax((log p + g) / tau). Small tau approaches
    Gumbel (argmax); the paper recommends tau = 0.3. Unlike Gumbel, one key and context give a
    full distribution, so repeated queries under one key differ. Not unbiased: over random keys
    the distribution is not exactly p.
    Detection (Logits-Addition): the chosen tokens have large g. Without the watermark g is
    standard Gumbel, mean Euler's gamma and variance pi^2 / 6, so
    z = (sum g - n gamma) / sqrt(n pi^2 / 6)  (the paper's sqrt(6T)/pi * (mean g - gamma))."""

    EULER = 0.5772156649015329

    def __init__(self, tau=0.3, context_width=4):
        self.tau, self.context_width = tau, context_width

    def gumbels(self, seeds, ids):
        return -torch.log(-torch.log(hashing.to_uniform(hashing.token_hash(seeds, ids))))

    def reweight(self, logp, ids, seeds):
        return torch.log_softmax((logp + self.gumbels(seeds, ids)) / self.tau, dim=-1)

    def test(self, seeds, tokens):
        n = tokens.numel()
        total = self.gumbels(seeds, tokens).double().sum().item()
        z = (total - n * self.EULER) / math.sqrt(n * math.pi ** 2 / 6)
        return z, 0.5 * math.erfc(z / math.sqrt(2))

    def null(self):
        return self.EULER, math.pi ** 2 / 6

    def evidence(self, seeds, tokens):
        return self.gumbels(seeds, tokens)[:, 0].double()


class SynthID(Scheme):
    """Dathathri et al. 2024 (SynthID-Text). Every candidate gets `depth` keyed random bits, one
    per tournament layer. A layer is a duel: draw two tokens from the current distribution and
    keep the one with the larger bit (a coin decides ties). That turns p(x) into
    p(x) * (1 + bit(x) - average bit). After `depth` layers the tokens whose bits are mostly 1
    have gained probability. Unbiased over keys.
    Detection: the bits of the chosen tokens are 1 more often than half the time."""

    skip_repeats = True

    def __init__(self, depth=30, context_width=4):
        self.depth, self.context_width = depth, context_width

    def bits(self, seeds, ids):
        """The keyed bits, shape (depth, B, k): a separate hash (salt) per layer."""
        return torch.stack([hashing.token_hash(seeds, ids, salt=layer + 1) >> 31
                            for layer in range(self.depth)]).float()

    def reweight(self, logp, ids, seeds):
        p = logp.exp()
        for g in self.bits(seeds, ids):
            # clamp: float rounding can push the factor a hair below 0
            p = p * (1 + g - (p * g).sum(-1, keepdim=True)).clamp_min(0)
        return torch.log(p / p.sum(-1, keepdim=True))

    def test(self, seeds, tokens):
        g = self.bits(seeds, tokens)
        return ztest(g.sum().item(), g.numel(), 0.5)

    def null(self):
        return 0.5, 0.25 / self.depth

    def evidence(self, seeds, tokens):
        return self.bits(seeds, tokens)[:, :, 0].mean(0)  # the mean of the token's bits


class DiPmark(Scheme):
    """Wu et al. 2024. The key puts the candidates in a random order, and their probabilities
    are laid end to end on the line [0, 1]. The first `alpha` of the line is thrown away and the
    last `alpha` counts double, so probability moves towards the end of the order. Unbiased over
    keys; alpha=0.5 is the gamma-reweight of Hu et al. 2024.
    Detection: tokens from the second half of the order turn up more often than half the time."""

    skip_repeats = True

    def __init__(self, alpha=0.4, context_width=4):
        self.alpha, self.context_width = alpha, context_width

    def stretch(self, t):
        """Where a point t of the line [0, 1] ends up after the reweighting."""
        return (t - self.alpha).clamp_min(0) + (t - (1 - self.alpha)).clamp_min(0)

    def reweight(self, logp, ids, seeds):
        order = hashing.token_hash(seeds, ids).argsort(-1)  # keyed order: ascending hash
        p = logp.exp().gather(-1, order)
        end = p.cumsum(-1)  # each token covers the piece [end - p, end] of the line
        new = (self.stretch(end) - self.stretch(end - p)).clamp_min(0)
        new = torch.zeros_like(new).scatter(-1, order, new)  # back to the original order
        return torch.log(new / new.sum(-1, keepdim=True))

    def test(self, seeds, tokens):
        late = hashing.token_hash(seeds, tokens) >= 2**31  # upper half of the hashes = end of the order
        return ztest(late.sum().item(), late.numel(), 0.5)

    def null(self):
        return 0.5, 0.25

    def evidence(self, seeds, tokens):
        return (hashing.token_hash(seeds, tokens)[:, 0] >= 2**31).float()
