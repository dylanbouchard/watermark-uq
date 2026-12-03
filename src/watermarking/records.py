"""What a watermarked generation leaves behind, the same for every backend (Together, vLLM).

The scorers in scorers.py read only these two classes.
"""
from dataclasses import dataclass, field


@dataclass
class Step:
    """One generated token. The two distributions are over `candidates`, most likely first."""
    candidates: list   # token strings
    logp_clean: list   # log p: the model, after temperature and top-k
    logp_wm: list      # log q: what the token was drawn from (-inf where q is 0)
    chosen: int        # index of the drawn token
    watermarked: bool  # False: no scheme, or the step was skipped as a repeated context
    candidate_ids: list = None  # the ids the watermark hashed (None: derived from the strings)
    logp_raw: list = None  # the model's own log-probabilities of the candidates, normalised
    #                        over the whole vocabulary, before temperature and top-k (vLLM)


@dataclass
class Generation:
    text: str            # the answer (without the stop token)
    tokens: list         # every drawn token as text, including a final stop token
    finish_reason: str   # "stop": the model ended the answer; "length": the length limit
    steps: list = field(default_factory=list)
    ids: list = None         # the id of every drawn token (None: derived from `tokens`)
    prefix_ids: list = None  # the ids before the answer that seed its first tokens: the
    #                          prompt's tokens (vLLM), or None for zeros (Together)

    @classmethod
    def from_dict(cls, d):
        """Back from dataclasses.asdict (for example a line written by scripts/run_vllm.py)."""
        return cls(**{**d, "steps": [Step(**s) for s in d.get("steps", [])]})

    def logprobs(self, view="clean"):
        """Log-probability of each drawn token under p (view="clean") or q (view="wm")."""
        return [(s.logp_clean if view == "clean" else s.logp_wm)[s.chosen] for s in self.steps]

    def sequence(self, h):
        """(ids, prompt_len) as Scheme.detect takes them: the context before the answer, then
        the answer's token ids."""
        from .together import token_id

        prefix = [0] * h if self.prefix_ids is None else list(self.prefix_ids)
        ids = self.ids if self.ids is not None else [token_id(t) for t in self.tokens]
        return prefix + list(ids), len(prefix)

    def detect(self, scheme, key):
        """Test this answer for the watermark of `key`: {"z", "p", "n"}."""
        ids, prompt_len = self.sequence(scheme.context_width)
        return scheme.detect(key, ids, prompt_len)
