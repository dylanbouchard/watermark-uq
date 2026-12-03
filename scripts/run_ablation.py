"""Reference samples for the ablations of echoed-salt generation (appendix of the paper, section on ablations).

    PYTHONPATH=src python scripts/run_ablation.py --model Qwen/Qwen3-8B --check \\
        --prompts data/triviaqa_1000.jsonl --out-dir results/ablation/triviaqa --max-tokens 64
    ... --limit 5        # a pilot: the first 5 questions only, written to <out-dir>/limit5/
    ... --arms salt1 salt2 salt4 salt8 salt16                                   # salt length (3.3)
    ... --arms orig fixed fresh salted --schemes SynthID GumbelSoft --detect 50 \\
        --params '{"SynthID": {"depth": 10}, "GumbelSoft": {"tau": 0.15}}'      # strength (3.4)

Echoed against prompt-only salts, and salt diversity (3.1 and 3.2, the default arms)

The response being scored is not generated here: it is the original response of the main run
(results/<dataset>/table/text.jsonl.gz). For every question and condition (no watermark, SynthID,
GumbelSoft) this script draws the reference samples in five ways ("arms"):

    fixed       m samples under the fixed key, no salt (standard sampling)
    fresh       m samples, each under its own key, no salt. Not drawn without a watermark, where
                it is the same procedure as fixed.
    promptsalt  m samples under the fixed key. Each prompt ends with its own salt, and the model
                is not asked to repeat it.
    samesalt    samples under the fixed key that all start with the same echoed salt
    salted      samples under the fixed key, each starting with its own echoed salt (the method)

In the two echoed arms a reply counts only if it starts with its salt. Sampling goes on until m
replies count, up to --cap attempts per question and condition (Algorithm 1 of the paper).

Salts: one per attempt and question (salts_of), the same in every condition and arm, ending in
pairwise distinct characters and therefore in distinct tokens. promptsalt uses the salts of the
first m attempts, samesalt the first salt only.

Salt length (3.3): the arms salt<L>, for example salt4

    salt<L>     as salted, but every salt is exactly L tokens long under the model's own tokenizer
                (token_salt: capital consonants, the salts of one question end in different tokens)

Three things differ from salted, because the salts are short:
  - A reply counts only if the salt is alone on its first line (strip_alone). The test of the
    other arms, "starts with the salt", would take the answer "72" for the salt "7" and answer "2".
  - The reply may be L + 1 tokens longer than --max-tokens (the salt and a line break), not 32
    tokens longer, so that the answer has the same room at every salt length.
  - The arm name gives the length asked for. What the model wrote is in every line of an echoed
    arm: "salt_tokens" (tokens that hold the echoed salt) and "sep_tokens" (tokens of white space
    between the salt and the answer); null if the reply does not start with the salt.

Watermark strength (3.4): --params

    --params '{"SynthID": {"depth": 10}}'   the settings of one or more watermarks, as JSON. They go
                into the request and into every output line ("params"), where load_row reads them.
                Repeat --params to do several settings with one start of the model.
    orig        one response per question under the fixed key, no salt: the response to be scored.
                It is needed because another strength gives other original responses, which also
                need new correctness labels (score_ablation.py --export-originals, then grade_tables.py).
    --detect N  also writes <model>.detect.jsonl.gz: N long answers per watermark (--detect-prompts,
                --detect-tokens) with the detection score "z" under the right key and "z_wrong_key"
                under another key. The answers of the datasets are too short to tell settings apart.

The files of a setting go to their own folder, <out-dir>/strength_<setting>/. --check tests the
watermarks at their default strength only; at another strength the --detect set is the test.

Output: one file per arm, <folder>/<model>.<arm>.jsonl.gz, with lines like those of run_vllm.py
plus "dup" (which occurrence of a repeated question) and "answer_text" (the reply used for scoring;
null if an echoed salt is missing). A file gets this name only when it is complete (".part" until
then), so every file without ".part" can be copied away; an arm whose file exists is skipped.
The skip looks at the file name only. A pilot (--limit) and a strength setting (--params) therefore
write to their own folders, and a rerun with other --schemes, --m, --cap or --key needs another --out-dir.

Several datasets with one start of the model: repeat --job PROMPTS OUT_DIR MAX_TOKENS in place of
--prompts, --out-dir and --max-tokens.
"""
import argparse
import collections
import gzip
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

import run_vllm  # noqa: E402
from watermarking.models import llm_kwargs  # noqa: E402
from watermarking.scorers import make_salt, salted, strip_salt  # noqa: E402
from watermarking.vllm_backend import (WatermarkLogitsProcessor, make_scheme, record_from_output,  # noqa: E402
                                       sampling_params)

ARMS = ("fixed", "fresh", "promptsalt", "samesalt", "salted")  # the arms of 3.1 and 3.2, the default
ECHOED = ("samesalt", "salted")  # arms whose replies must start with the salt; so must salt<L>
# The prompt-only salt. Whether a reply contains it anyway is recorded ("salt_in_reply").
PROMPT_ONLY = "{question}\n\nRequest ID: {salt}\nDo not mention the request ID in your reply."
SALT_LETTERS = "BCDFGHJKLMNPQRSTVWXZ"  # for salt<L>: no vowels, so no words, and no digits


def prompt_only(question, salt):
    return PROMPT_ONLY.format(question=question, salt=salt)


def salt_length(arm):
    """L of the arm salt<L>, None for every other arm."""
    found = re.fullmatch(r"salt(\d+)", arm)
    return int(found.group(1)) if found else None


def echoed(arm):
    return arm in ECHOED or salt_length(arm) is not None


def wanted(arm, m):
    """Replies wanted per question and condition: one original response, else m samples."""
    return 1 if arm == "orig" else m


def token_salt(rng, n_tokens, encode, used, tries=10_000):
    """A random code of two or more capital consonants that is exactly n_tokens tokens long under
    encode (text -> token ids, the model's tokenizer) and whose last token is not in `used`. The
    last token is then added to `used`: pass one set for all salts of a question (Algorithm 1)."""
    for _ in range(tries):
        salt = "".join(rng.choices(SALT_LETTERS, k=2))
        while len(encode(salt)) < n_tokens:
            salt += rng.choice(SALT_LETTERS)
        ids = encode(salt)
        if len(ids) == n_tokens and ids[-1] not in used:
            used.add(ids[-1])
            return salt
    raise RuntimeError(f"no salt of {n_tokens} tokens with an unused last token after {tries} draws")


def salts_of(item, key, cap, n_tokens=None, encode=None):
    """The salts of one question, one per attempt: the paper's codes, or with n_tokens (and the
    tokenizer's encode) codes of exactly that many tokens."""
    used = set()
    if n_tokens is None:
        rng = random.Random(f"{key}-{item['id']}")
        return [make_salt(rng, used=used) for _ in range(cap)]
    rng = random.Random(f"{key}-{item['id']}-{n_tokens}")
    return [token_salt(rng, n_tokens, encode, used) for _ in range(cap)]


def strip_alone(text, salt):
    """The answer of a reply whose first line is the salt and nothing else; None for any other reply."""
    first, _, rest = text.lstrip().partition("\n")
    return rest.strip() if first.strip() == salt else None


def echo_tokens(pieces, salt):
    """(tokens that hold the echoed salt, tokens of white space between it and the answer) of a
    reply given as the texts of its first tokens; (None, None) if it does not start with the salt."""
    start = 0
    while start < len(pieces) and not pieces[start].strip():  # white space before the salt
        start += 1
    text, n = "", start
    while n < len(pieces) and len(text.lstrip()) < len(salt):
        text += pieces[n]
        n += 1
    if not text.lstrip().startswith(salt):
        return None, None
    sep = 0
    while n + sep < len(pieces) and not pieces[n + sep].strip():
        sep += 1
    return n - start, sep


def request(arm, item, salts, j, key):
    """(item to prompt with, watermark key, salt) of attempt j of one question in one arm."""
    if arm in ("fixed", "orig"):
        return item, key, None
    if arm == "fresh":
        return item, key + 1 + j, None  # the keys of run_vllm.py's fresh samples
    if arm == "promptsalt":
        return run_vllm._salted_item(item, salts[j], prompt_only), key, salts[j]
    salt = salts[0] if arm == "samesalt" else salts[j]
    return run_vllm._salted_item(item, salt, salted), key, salt


def run_arm(generate, items, arm, schemes, m, cap, key, max_tokens, write, params=None, encode=None):
    """Sample one arm and pass every reply to write(record). generate(requests) returns one dict
    with "text" per request (a dict with item, scheme, key, max_tokens, params and echo: the salt
    the reply should start with, or None). params: {scheme: settings of that watermark}. encode:
    the tokenizer, needed for the arms salt<L>. Returns, per (question number, scheme), the
    attempts made and the replies that count."""
    params, length, want = params or {}, salt_length(arm), wanted(arm, m)
    cells = [(i, s) for i in range(len(items)) for s in schemes if not (arm == "fresh" and s == "none")]
    salts = [salts_of(item, key, cap, length, encode) for item in items]
    dups, seen = [], collections.Counter()
    for item in items:  # a question listed twice in the prompt file gets dup 0 and 1
        dups.append(seen[item["id"]])
        seen[item["id"]] += 1
    tried, counted = dict.fromkeys(cells, 0), dict.fromkeys(cells, 0)
    most = cap if echoed(arm) else want
    # room for the echoed salt: 32 tokens as run_vllm.py, or the short salt's own length and a line break
    tokens = max_tokens + (0 if not echoed(arm) else 32 if length is None else length + 1)
    strip = strip_alone if length else strip_salt
    while True:
        # each open cell gets as many new attempts as it still needs replies
        todo = [(i, s, j) for i, s in cells for j in range(tried[i, s], min(tried[i, s] + want - counted[i, s], most))]
        if not todo:
            return tried, counted
        asked = [request(arm, items[i], salts[i], j, key) for i, _, j in todo]
        replies = generate([{"item": it, "scheme": s, "key": k, "max_tokens": tokens, "params": params.get(s, {}),
                             "echo": salt if echoed(arm) else None}
                            for (_, s, _), (it, k, salt) in zip(todo, asked)])
        for (i, s, j), (_, k, salt), reply in zip(todo, asked, replies):
            answer = strip(reply["text"], salt) if echoed(arm) else reply["text"].strip()
            tried[i, s] += 1
            counted[i, s] += answer is not None
            extra = {"salt_in_reply": salt in reply["text"]} if arm == "promptsalt" else {}
            write({"id": items[i]["id"], "dup": dups[i], "variant": arm, "sample": j,
                   "scheme": None if s == "none" else s, "key": k, "salt": salt, "max_tokens": tokens,
                   "params": params.get(s, {}), **reply, "answer_text": answer, **extra})


def setting_name(params):
    """The folder of one strength setting, for example "strength_GumbelSoft-tau0.15_SynthID-depth10"."""
    return "strength_" + "_".join(f"{s}-{k}{v}" for s in sorted(params) for k, v in sorted(params[s].items()))


def folder_of(out_dir, limit, params=None):
    """Where the files go: the files of a pilot or of another watermark strength must not be
    found, and skipped, by the full run at the default strength."""
    folder = Path(out_dir) / setting_name(params) if params else Path(out_dir)
    return folder / f"limit{limit}" if limit else folder


def write_arm(path, generate, items, arm, schemes, args, meta, params=None, encode=None):
    """run_arm into `path`, which exists under that name only once it is complete."""
    if path.exists():
        print(f"{arm}: {path.name} exists, skipped", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with gzip.open(part, "wt", encoding="utf-8") as out:
        tried, counted = run_arm(generate, items, arm, schemes, args.m, args.cap, args.key, args.max_tokens,
                                 lambda record: out.write(json.dumps({**meta, **record}) + "\n"), params, encode)
    part.rename(path)
    want = wanted(arm, args.m)
    for s in schemes:
        cells = [c for c in tried if c[1] == s]
        if cells:
            print(f"{arm} {s}: {sum(tried[c] for c in cells)} attempts, {sum(counted[c] for c in cells)} replies count, "
                  f"{sum(counted[c] >= want for c in cells)}/{len(cells)} questions have {want}", flush=True)


def write_detect(path, generate, items, schemes, params, key, max_tokens, meta):
    """<model>.detect.jsonl.gz: one long answer per prompt and watermark under the fixed key, with
    its detection score under that key ("z") and under another key ("z_wrong_key")."""
    if path.exists():
        print(f"detect: {path.name} exists, skipped", flush=True)
        return
    params = params or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    todo = [(item, s) for s in schemes if s != "none" for item in items]
    replies = generate([{"item": item, "scheme": s, "key": key, "max_tokens": max_tokens, "params": params.get(s, {}),
                         "echo": None} for item, s in todo])
    scores = collections.defaultdict(list)
    with gzip.open(part, "wt", encoding="utf-8") as out:
        for (item, s), reply in zip(todo, replies):
            scheme = make_scheme(s, params.get(s, {}))
            ids, start = reply["prompt_ids"] + reply["token_ids"], len(reply["prompt_ids"])
            z, z_wrong = scheme.detect(key, ids, start)["z"], scheme.detect(key + 1, ids, start)["z"]
            scores[s].append((z, z_wrong))
            out.write(json.dumps({**meta, "id": item["id"], "variant": "detect", "scheme": s, "key": key,
                                  "max_tokens": max_tokens, "params": params.get(s, {}), **reply,
                                  "z": z, "z_wrong_key": z_wrong}) + "\n")
    part.rename(path)
    for s, zs in scores.items():
        print(f"detect {s} {params.get(s, {})}: {len(zs)} answers, mean z {sum(z for z, _ in zs) / len(zs):.2f}, "
              f"{sum(z > 4 for z, _ in zs)} above 4; wrong key: mean z {sum(w for _, w in zs) / len(zs):.2f}, "
              f"{sum(w > 4 for _, w in zs)} above 4", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompts")
    p.add_argument("--out-dir")
    p.add_argument("--max-tokens", type=int, help="as in the main run: 64 for TriviaQA, 32 for GSM-Plus")
    p.add_argument("--job", nargs=3, action="append", default=[], metavar=("PROMPTS", "OUT_DIR", "MAX_TOKENS"),
                   help="one dataset, in place of --prompts --out-dir --max-tokens (repeatable)")
    p.add_argument("--arms", nargs="+", default=list(ARMS), help=f"from {' '.join(ARMS)}, orig, and salt<L> such as salt4")
    p.add_argument("--schemes", nargs="+", default=["none", "SynthID", "GumbelSoft"])
    p.add_argument("--m", type=int, default=5, help="replies wanted per question and condition")
    p.add_argument("--cap", type=int, default=10, help="most attempts per question and condition in the echoed arms")
    p.add_argument("--key", type=int, default=42)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--limit", type=int, default=None, help="only the first LIMIT questions (pilot)")
    p.add_argument("--params", action="append", default=[],
                   help='one strength setting as JSON, for example \'{"SynthID": {"depth": 10}}\' (repeatable)')
    p.add_argument("--detect", type=int, default=0, help="long answers per watermark for the detection score (0: none)")
    p.add_argument("--detect-prompts", default=str(ROOT / "data" / "factscore_100w.jsonl"))
    p.add_argument("--detect-tokens", type=int, default=200)
    p.add_argument("--check", action="store_true", help="run_vllm.py's self-test of the watermarks first (default strength)")
    p.add_argument("--max-model-len", type=int, default=8192)
    args = p.parse_args()
    args.thinking = False  # read by run_vllm.check

    # everything that can be wrong in the command line stops here, before the model is loaded
    unknown = [a for a in args.arms if a not in ARMS + ("orig",) and not salt_length(a)]
    if unknown:
        p.error(f"unknown arms: {' '.join(unknown)}")
    jobs = args.job or [(args.prompts, args.out_dir, args.max_tokens)]
    if None in jobs[0]:
        p.error("give --prompts, --out-dir and --max-tokens, or --job")
    settings = [json.loads(text) for text in args.params] or [{}]
    for params in settings:
        for name, values in params.items():
            make_scheme(name, values)

    def read(path, limit):
        return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()][:limit]

    from vllm import LLM
    run_vllm.MODEL = args.model  # chat_prompts applies this model's settings
    llm = LLM(args.model, logits_processors=[WatermarkLogitsProcessor], max_logprobs=args.top_k,
              max_model_len=args.max_model_len, **llm_kwargs(args.model))
    tok = llm.get_tokenizer()
    if args.check:
        run_vllm.check(llm, tok, args)
        if args.params:
            print("the self-test above is at the default strength; see the detect lines for each setting", flush=True)

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    def generate(requests):
        prompts = [run_vllm.chat_prompts(tok, [r["item"]])[0] for r in requests]
        params = [sampling_params(None if r["scheme"] == "none" else r["scheme"], key=r["key"],
                                  temperature=args.temperature, top_k=args.top_k, params=r["params"],
                                  max_tokens=r["max_tokens"], detokenize=False) for r in requests]
        records = [record_from_output(output, top_k=args.top_k) for output in llm.generate(prompts, params)]
        for r, record in zip(requests, records):
            record["text"] = tok.decode(record["token_ids"], skip_special_tokens=True)
            if r["echo"]:  # a salt has at most one token per character
                pieces = [tok.decode([t]) for t in record["token_ids"][: len(r["echo"]) + 8]]
                record["salt_tokens"], record["sep_tokens"] = echo_tokens(pieces, r["echo"])
        return records

    stem = args.model.replace("/", "__")
    for prompts, out_dir, max_tokens in jobs:
        items = read(prompts, args.limit)
        args.max_tokens = int(max_tokens)  # read by write_arm
        meta = {"model": args.model, "dataset": Path(prompts).stem, "temperature": args.temperature, "top_k": args.top_k}
        for params in settings:
            folder = folder_of(out_dir, args.limit, params)
            for arm in args.arms:
                write_arm(folder / f"{stem}.{arm}.jsonl.gz", generate, items, arm, args.schemes, args, meta, params, encode)
            if args.detect:
                write_detect(folder / f"{stem}.detect.jsonl.gz", generate, read(args.detect_prompts, args.detect),
                             args.schemes, params, args.key, args.detect_tokens,
                             {**meta, "dataset": Path(args.detect_prompts).stem})
    print("ablation samples done", flush=True)


if __name__ == "__main__":
    main()
