"""Write a prompts file for scripts/run_vllm.py from a short-form QA dataset.

The prompt files of the paper:

    python scripts/make_prompts.py --dataset triviaqa --n 1000 --out data/triviaqa_1000.jsonl
    python scripts/make_prompts.py --dataset nq_open --n 1000 --out data/nq_open_1000.jsonl
    python scripts/make_prompts.py --dataset popqa --n 1000 --out data/popqa_1000.jsonl
    python scripts/make_prompts.py --dataset gsm_plus --n 1000 --out data/gsm_plus_1000.jsonl
    python scripts/make_prompts.py --dataset factscore --n 500 --words 100 --out data/factscore_100w.jsonl

(--dataset math is also available but not used in the paper.)

One line per question: {"id", "messages", "answers", "meta"}. "answers" holds the reference
answers for grading later and "meta" the fields used to slice results (PopQA popularity, MATH
level and subject); run_vllm.py ignores both. The questions are a fixed random sample (--seed),
so every model answers the same ones. TriviaQA rows carry no "meta".
"""
import argparse
import json
import random
from pathlib import Path

INSTRUCTION = "Answer the following question with a short answer only, no explanation.\n\nQuestion: {q}"
INSTRUCTIONS = {
    "math": "Solve the following math problem. Reason step by step, then give the final answer "
            "in \\boxed{{}}.\n\nProblem: {q}",
    "gsm_plus": "Answer the following math problem with the final number only, no explanation or "
                "working.\n\nProblem: {q}",
    "factscore": "Tell me a bio of {q}.",  # the original FactScore prompt, verbatim
}

MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus"]
MATH_LEVELS = ("Level 4", "Level 5")
POPQA_BINS = 5  # popularity strata, equal numbers of questions from each


def triviaqa(n, seed):
    from datasets import load_dataset

    data = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    rows = random.Random(seed).sample(range(len(data)), n)
    for i in rows:
        item = data[i]
        yield {"id": item["question_id"], "question": item["question"],
               "answers": sorted(set(item["answer"]["aliases"]) | {item["answer"]["value"]})}


def nq_open(n, seed):
    """NQ-Open validation split (3,610 questions). The answer key is incomplete: grade with a
    judge that accepts answers equivalent to a reference, not only matching ones."""
    from datasets import load_dataset

    data = load_dataset("google-research-datasets/nq_open", split="validation")
    for i in random.Random(seed).sample(range(len(data)), n):
        item = data[i]
        yield {"id": f"nq_open-validation-{i}", "question": item["question"],
               "answers": list(item["answer"]), "meta": {}}


def popqa(n, seed):
    """PopQA, stratified by subject popularity: the questions are split into POPQA_BINS equal-size
    bins of s_pop (Wikipedia page views) and the same number is drawn from each, so that rare
    entities do not dominate the sample and damage can be analysed by popularity."""
    from datasets import load_dataset

    data = load_dataset("akariasai/PopQA", split="test")
    order = sorted(range(len(data)), key=lambda i: data[i]["s_pop"])
    bins = [order[b * len(order) // POPQA_BINS:(b + 1) * len(order) // POPQA_BINS] for b in range(POPQA_BINS)]
    rng = random.Random(seed)
    for b, members in enumerate(bins):
        for i in rng.sample(members, n // POPQA_BINS + (b < n % POPQA_BINS)):
            item = data[i]
            yield {"id": str(item["id"]), "question": item["question"],
                   "answers": json.loads(item["possible_answers"]),
                   "meta": {"s_pop": item["s_pop"], "pop_bin": b, "relation": item["prop"]}}


def last_boxed(solution):
    """Contents of the last \\boxed{...} (or \\fbox{...}) in a MATH solution, braces balanced."""
    start = max(solution.rfind("\\boxed{"), solution.rfind("\\fbox{"))
    if start < 0:
        return None
    i = solution.index("{", start) + 1
    depth = 1
    for j in range(i, len(solution)):
        depth += {"{": 1, "}": -1}.get(solution[j], 0)
        if depth == 0:
            return solution[i:j].strip()
    return None


def math_l45(n, seed):
    """MATH (Hendrycks et al.) test set, Levels 4 and 5 only (about 2,500 problems). The reference
    answer is the last \\boxed{} of the official solution; grade with the judge plus a symbolic
    equivalence check, since equal answers can be written differently (0.5 vs \\frac12)."""
    from datasets import load_dataset

    pool = []
    for subject in MATH_SUBJECTS:
        data = load_dataset("EleutherAI/hendrycks_math", subject, split="test")
        for i, item in enumerate(data):
            answer = last_boxed(item["solution"])
            if item["level"] in MATH_LEVELS and answer:
                pool.append({"id": f"math-test-{subject}-{i}", "question": item["problem"], "answers": [answer],
                             "meta": {"level": int(item["level"].split()[-1]), "subject": subject}})
    yield from random.Random(seed).sample(pool, n)


GSM_PLUS_TYPES = ["numerical substitution", "digit expansion", "integer-decimal-fraction conversion",
                  "adding operation", "reversing operation", "problem understanding", "distraction insertion"]


def gsm_plus(n, seed):
    """GSM-Plus (Li et al. 2024): GSM8K test problems rewritten eight ways. The "critical
    thinking" rewrites are left out: they are unanswerable by design (reference "None"). The
    sample uses n distinct GSM8K seed problems, so no two items are rewrites of the same
    question, spread evenly over the seven remaining rewrite types. Answers are numbers
    (integers, decimals or fractions); grade with the judge or by numeric match."""
    from datasets import load_dataset

    data = load_dataset("qintongli/GSM-Plus", split="test")
    by_seed = {}
    for i, item in enumerate(data):
        if item["perturbation_type"] in GSM_PLUS_TYPES:
            by_seed.setdefault(item["seed_question"], {})[item["perturbation_type"]] = i
    rng = random.Random(seed)
    seeds = rng.sample(sorted(s for s, types in by_seed.items() if len(types) == len(GSM_PLUS_TYPES)), n)
    for k, s in enumerate(seeds):
        kind = GSM_PLUS_TYPES[k % len(GSM_PLUS_TYPES)]
        i = by_seed[s][kind]
        item = data[i]
        yield {"id": f"gsm_plus-test-{i}", "question": item["question"],
               "answers": [item["answer"].strip().replace(",", "")],
               "meta": {"perturbation_type": kind, "seed_answer": item["seed_answer"]}}


FACTSCORE_BINS = ["very rare", "rare", "medium", "freq", "very freq"]
WIKI_API = "https://en.wikipedia.org/w/api.php"
MIN_ARTICLE_CHARS = 500  # stubs this short leave too little to grade a biography against
WIKI_HEADERS = {"User-Agent": "watermark-uq-research/0.1 (FactScore knowledge source; python-requests)"}


def wikipedia_article(session, title):
    """The current English Wikipedia article for title, as plain text (redirects followed), with
    the revision it came from. None if the page is missing or is a disambiguation page."""
    import time

    params = {"action": "query", "format": "json", "formatversion": 2, "titles": title, "redirects": 1,
              "prop": "extracts|revisions|pageprops|info", "explaintext": 1, "exsectionformat": "plain",
              "rvprop": "ids|timestamp", "ppprop": "wikibase_item|disambiguation", "inprop": "url"}
    for attempt in range(8):
        time.sleep(1.0)  # serial and throttled: the API answers bursts with 429
        response = session.get(WIKI_API, params=params, headers=WIKI_HEADERS, timeout=60)
        if response.status_code == 200:
            break
        retry_after = response.headers.get("Retry-After", "")
        time.sleep(int(retry_after) if retry_after.isdigit() else min(5 * 2 ** attempt, 120))
    response.raise_for_status()
    page = response.json()["query"]["pages"][0]
    if page.get("missing") or "disambiguation" in page.get("pageprops", {}) or not page.get("extract"):
        return None
    revision = page["revisions"][0]
    return {"title": page["title"], "pageid": page["pageid"], "revid": revision["revid"],
            "rev_timestamp": revision["timestamp"], "url": page["fullurl"],
            "wikidata": page.get("pageprops", {}).get("wikibase_item"), "text": page["extract"]}


def factscore(n, seed):
    """FactScore (Min et al. 2023) unlabelled entities: 500 people with English Wikipedia pages,
    100 from each of five popularity bins (very rare to very frequent) and balanced over four
    world regions. The entity list comes from the HF mirror of the release; the reference is the
    entity's *current* Wikipedia article fetched through the MediaWiki API (not the April 2023
    dump the original grader used), stored as the single answer, with its revision id and
    timestamp in meta so the knowledge source is pinned. Entities whose page is missing or now a
    disambiguation page, or whose article is a stub under MIN_ARTICLE_CHARS, are dropped and
    reported. n < 500 samples equally from each bin."""
    import requests
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("chentong00/fact-eval-data-factscore", "data.factscore.jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line)["metadata"] for line in f]
    rng = random.Random(seed)
    chosen = []
    for b, name in enumerate(FACTSCORE_BINS):
        members = [r for r in rows if r["frequency"] == name]
        chosen += rng.sample(members, min(len(members), n // len(FACTSCORE_BINS) + (b < n % len(FACTSCORE_BINS))))
    session = requests.Session()
    dropped = []
    for r in chosen:
        article = wikipedia_article(session, r["entity"])
        if article is None or len(article["text"]) < MIN_ARTICLE_CHARS:
            dropped.append(r["entity"])
            continue
        text = article.pop("text")
        yield {"id": f"factscore-{article['pageid']}", "question": r["entity"], "answers": [text],
               "meta": {"entity": r["entity"], "pop_bin": FACTSCORE_BINS.index(r["frequency"]),
                        "frequency": r["frequency"], "region": r["region"], **article}}
    if dropped:
        print(f"dropped {len(dropped)} entities with no usable Wikipedia article: {dropped}")


DATASETS = {"triviaqa": triviaqa, "nq_open": nq_open, "popqa": popqa, "math": math_l45, "gsm_plus": gsm_plus, "factscore": factscore}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="nq_open")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--words", type=int, default=None,
                        help="FActScore only: ask for a bio 'in about N words' (the paper uses 100)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for item in DATASETS[args.dataset](args.n, args.seed):
            content = INSTRUCTIONS.get(args.dataset, INSTRUCTION).format(q=item["question"])
            if args.words:
                assert args.dataset == "factscore", "--words applies to FActScore only"
                content = content[:-1] + f" in about {args.words} words."
                item["meta"]["prompt_variant"] = f"FActScore prompt + 'in about {args.words} words'"
            row = {"id": item["id"], "answers": item["answers"]}
            if "meta" in item:
                row["meta"] = item["meta"]
            row["messages"] = [{"role": "user", "content": content}]
            out.write(json.dumps(row) + "\n")
            count += 1
    print(f"wrote {count} prompts to {args.out}")
