"""LUQ-style claim NLI: each claim of an original response against every sampled response of the
same question and condition, as in uqlm's UnitResponseScorer (arXiv:2602.17431; LUQ, Zhang et
al. 2024): premise = the sampled response, hypothesis = the claim, microsoft/deberta-large-mnli,
uqlm's NLI.predict_batch preprocessing (strings cut at 2,000 characters, longest_first token
truncation at the model's 512-token limit, softmax over [contradiction, neutral, entailment]),
run in half precision on GPU as uqlm's NLI(use_fp16=True) (--no-fp16 for uqlm's fp32 default).

    python scripts/claim_nli.py results/factscore_100w

Claims come from <model>.claims.jsonl.gz (scripts/decompose_claims.py); sampled responses from
<model>.jsonl.gz: per condition the 15 samples besides the original (fixed 1-5 under the
original's key, fresh 1-5 under new keys, salted 1-5 with the echoed salt stripped; or persent 1-5, per-sentence salts stripped (a preamble before the first salt dropped), from
scripts/run_persent.sh; a salted sample whose salt was not echoed has no answer and is left out,
as in score_uq.py).

Writes <model>.claim_nli.jsonl.gz, one row per (question, condition):
    {"id", "scheme", "claims": [...],
     "samples": [{"variant", "sample", "key"}, ...],          # the premises, in column order
     "logits": [[[c, n, e] per sample] per claim],            # raw model logits
     "probs":  [[[c, n, e] per sample] per claim]}            # softmax of the logits
From these, uqlm's claim scores are entail = probs[..., 2], noncontradiction = 1 - probs[..., 0],
contrasted entailment = e / (e + c), each averaged over the samples of the chosen variant(s).
"""
import argparse
import glob
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from watermarking.scorers import strip_salts  # noqa: E402

NLI_MODEL = "microsoft/deberta-large-mnli"
MAX_CHARS = 2000  # uqlm NLI max_length
VARIANTS = ("fixed", "fresh", "salted", "persent")


PERSENT_M = 5  # persent samples kept per cell: the first compliant ones in sample order


def _records(path):
    """The records of <model>.jsonl.gz, then those of <model>.persent_topup.jsonl.gz if present
    (scripts/topup_persent.py)."""
    topup = Path(str(path).removesuffix(".jsonl.gz") + ".persent_topup.jsonl.gz")
    for p in [path] + ([topup] if topup.exists() else []):
        with gzip.open(p, "rt") as f:
            for line in f:
                yield json.loads(line)


def load_samples(path):
    """(id, scheme) -> list of ({"variant", "sample", "key"}, text) for the sampled responses."""
    out = {}
    for r in _records(path):
        if r["variant"] == "fixed" and r["sample"] == 0:
            continue
        if r["variant"] == "persent":  # a preamble before the first salt is dropped, not the sample
            text = strip_salts(r["text"], r["salt"], allow_preamble=True)[0]
        else:
            text = r.get("answer_text") if r["variant"] == "salted" else r.get("text")
        if text is None:
            continue
        out.setdefault((r["id"], r["scheme"]), []).append(
            ({"variant": r["variant"], "sample": r["sample"], "key": r["key"]}, text))
    for key, v in out.items():
        v.sort(key=lambda s: (VARIANTS.index(s[0]["variant"]), s[0]["sample"]))
        persent = [s for s in v if s[0]["variant"] == "persent"]
        if len(persent) > PERSENT_M:  # a topped-up cell: keep the first m compliant samples
            drop = {id(s) for s in persent[PERSENT_M:]}
            out[key] = [s for s in v if id(s) not in drop]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                    help="half precision on GPU, as uqlm's NLI(use_fp16=True); --no-fp16 for fp32")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(dev).eval()
    if args.fp16 and dev == "cuda":
        model = model.half()  # uqlm NLI(use_fp16=True)
    print(f"NLI precision: {'fp16' if args.fp16 and dev == 'cuda' else 'fp32'}", flush=True)
    max_tokens = 512
    assert model.config.id2label[0].lower() == "contradiction" and model.config.id2label[2].lower() == "entailment"

    for cpath in sorted(glob.glob(f"{args.dir}/*.claims.jsonl.gz")):
        name = Path(cpath).name.removesuffix(".claims.jsonl.gz")
        out = Path(args.dir) / f"{name}.claim_nli.jsonl.gz"
        if out.exists():
            print(f"{name}: exists, skipped", flush=True)
            continue
        samples = load_samples(Path(args.dir) / f"{name}.jsonl.gz")
        groups = [json.loads(l) for l in gzip.open(cpath, "rt")]
        pairs = []  # (group index, claim index, sample index, premise, hypothesis)
        for g, row in enumerate(groups):
            for i, claim in enumerate(row["claims"]):
                for j, (_, text) in enumerate(samples.get((row["id"], row["scheme"]), [])):
                    pairs.append((g, i, j, text[:MAX_CHARS], claim[:MAX_CHARS]))
        print(f"{name}: {len(groups)} originals, {sum(len(r['claims']) for r in groups)} claims, "
              f"{len(pairs)} pairs", flush=True)
        logits = np.zeros((len(pairs), 3), dtype=np.float32)
        order = sorted(range(len(pairs)), key=lambda k: len(pairs[k][3]) + len(pairs[k][4]))
        t0 = time.time()
        for s in range(0, len(order), args.batch):
            idx = order[s:s + args.batch]
            enc = tok([pairs[k][3] for k in idx], [pairs[k][4] for k in idx], padding=True,
                      truncation="longest_first", max_length=max_tokens, return_tensors="pt").to(dev)
            with torch.no_grad():
                logits[idx] = model(**enc).logits.float().cpu().numpy()
            if (s // args.batch) % 100 == 0:
                print(f"  {s}/{len(pairs)}  {time.time() - t0:.0f}s", flush=True)
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        cells = {}
        for k, (g, i, j, _, _) in enumerate(pairs):
            cells[(g, i, j)] = k
        tmp = out.with_suffix(".gz.part")
        with gzip.open(tmp, "wt") as w:
            for g, row in enumerate(groups):
                meta = samples.get((row["id"], row["scheme"]), [])
                L = [[logits[cells[(g, i, j)]].tolist() for j in range(len(meta))] for i in range(len(row["claims"]))]
                P = [[probs[cells[(g, i, j)]].tolist() for j in range(len(meta))] for i in range(len(row["claims"]))]
                w.write(json.dumps({"id": row["id"], "scheme": row["scheme"], "claims": row["claims"],
                                    "samples": [m for m, _ in meta], "logits": L, "probs": P}) + "\n")
        tmp.rename(out)
        print(f"{name}: wrote {out.name} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
