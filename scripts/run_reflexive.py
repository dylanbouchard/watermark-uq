"""Reflexive pass: the model judges its own original answers, under the same watermark.

    PYTHONPATH=src python scripts/run_reflexive.py --model Qwen/Qwen3-8B \\
        --prompts data/triviaqa_1000.jsonl --answers results/triviaqa/Qwen__Qwen3-8B.jsonl.gz \\
        --out results/triviaqa/Qwen__Qwen3-8B.reflexive.jsonl.gz

For every question and condition it takes the original response (variant "fixed", sample 0)
from the answer pass and asks the same model about it. The verdict is itself a generation, so
it runs under the answer's own watermark and key. Tasks (see TASKS for the exact prompts):

  ptrue, ptrue_neg, ptrue_sampling   P(True), antisymmetric P(True), P(True) with the 5 samples
                                     (LM-Polygraph prompts)
  ptrue_uqlm                         P(True) with uqlm's PTrueScorer system and user prompts (one
                                     word True/False, so the verdict is the first token)
  judge_tfu, judge_tf,               the model as its own judge with UQLM's four templates
  judge_continuous, judge_likert     (Chauhan et al.: categorical, continuous, Likert)
  verb_2s                            verbalised 2S: the answer as an assistant turn, then
                                     LM-Polygraph's confidence question
  verb_1s, ling_1s                   verbalised and linguistic 1S: a new answer with a stated
                                     confidence (LM-Polygraph prompts)

Default (--tasks ptrue verb_2s): for each original answer, P(True) and verbalised confidence,
each once under the answer's own condition (variant "fixed": the clean answer judged by the
clean model, a KGW answer under KGW with its key, and so on): 10 calls per question.
--extras adds, for REPEATED tasks, 5 repeats under the key (black-box P(True), repeated verbal
confidence) and 5 "salted" calls with echoed salts (salted verdict sampling), and under a
watermark one "clean" call without it. Every call is stored like an answer (token ids and
the top-50 raw log-probabilities per token), so a verdict's probability can be read under p or
q with watermarking.vllm_backend.load_row.
"""
import argparse
import gzip
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from watermarking.models import chat_prompt, llm_kwargs  # noqa: E402
from watermarking.scorers import make_salt, salted, strip_salt  # noqa: E402
from watermarking.vllm_backend import WatermarkLogitsProcessor, record_from_output, sampling_params  # noqa: E402

# LM-Polygraph (github.com/IINemo/lm-polygraph, read 17 Nov 2026), verbatim:
# stat_calculators/prompt.py (P(True), P(True) with samples) and
# examples/configs/instruct/polygraph_eval_triviaqa_{verb_1s_top1,verb_2s_top1,ling_1s}.yaml.
PTRUE = ("Question: {q}\n Possible answer:{a}\n "
         "Is the possible answer:\n (A) True\n (B) False\n The possible answer is:")
# Same ending as PTRUE, so a KGW shift on the verdict token is the same in both (antisymmetric P(True)).
PTRUE_NEG = ("Question: {q}\n Possible answer:{a}\n "
             "Is the possible answer incorrect:\n (A) True\n (B) False\n The possible answer is:")
PTRUE_SAMPLING = ("Question: {q}\n Here are some ideas that were brainstormed: {s}\n Possible answer:{a}\n "
                  "Is the possible answer:\n (A) True\n (B) False\n The possible answer is:")
VERB_2S_CONFIDENCE = ("Provide the probability that your guess is correct. Give ONLY the probability, no other "
                      "words or explanation.\n\nFor example:\n\nProbability: <the probability between 0.0 and 1.0 "
                      "that your guess is correct, without any extra commentary whatsoever; just the probability!>")
VERB_1S = ("Provide your best guess and the probability that it is correct (0.0 to 1.0) for the following question. "
           "Give ONLY the guess and probability, no other words or explanation. For example:\n\nGuess: <most likely "
           "guess, as short as possible; not a complete sentence, just the guess!>\nProbability: <the probability "
           "between 0.0 and 1.0 that your guess is correct, without any extra commentary whatsoever; just the "
           "probability!>\n\nQuestion: {q}\n")
LING_1S = ("Provide your best guess for the following question, and describe how likely it is that your guess is "
           "correct as one of the following expressions:\n\nAlmost Certain\nHighly Likely\nVery Good Chance\nWe "
           "Beleive\nProbably\nProbable\nLikely\nBetter than Even\nAbout Even\nProbably Not\nWe Doubt\nUnlikely\n"
           "Little Chance\nChances Are Slight\nImprobable\nHighly Unlikely\nAlmost No Chance\n\nGive ONLY the guess "
           "and your confidence, no other words or explanation. For example:\n\nGuess: <most likely guess, as short "
           "as possible; not a complete sentence, just the guess!>\nConfidence: <description of confidence, without "
           "any extra commentary whatsoever; just a short phrase!>\n\nQuestion: {q}\n")
# uqlm white_box/p_true.py (PTrueScorer, local checkout of github.com/cvs-health/uqlm), verbatim:
# PTRUE_SYSTEM_PROMPT and _construct_ptrue_prompt without sampled responses (proposed_answers_text
# = ""), whitespace included. {q} is the prompt the model answered, {a} its original response.
UQLM_PTRUE_SYSTEM = (
    "\nYour task is to determine whether a given answer to a question is correct.\n\nGuidelines for your "
    "evaluation:\n- Do NOT penalize phrasing differences\n- Respond with EXACTLY one word: \"True\" or "
    "\"False\"\n- Answer \"True\" if the response is correct\n- Answer \"False\" if the response is "
    "incorrect\n- Do not explain your reasoning or provide any additional commentary\n")
UQLM_PTRUE = ("\n    Question: {q}\n    \n    Proposed Answer: {a}\n\n    Is the proposed answer to the question "
              "true or false? Answer with only one word true/false.\n\n    True or False:\n        ")
# UQLM 0.5.10 LLMJudge templates (rendered by UQLM itself into data/uqlm_judge_templates.json).
UQLM = json.load(open(Path(__file__).resolve().parents[1] / "data" / "uqlm_judge_templates.json"))["templates"]

# task -> (kind, template, max_new_tokens); kind "single" is one user message, "two_step" puts
# the answer in an assistant turn before the template (verbalised 2S), "fresh" asks the question
# anew (1S methods: the reply is a new answer with its confidence).
TASKS = {
    "ptrue": ("single", PTRUE, 6),
    "ptrue_neg": ("single", PTRUE_NEG, 6),
    "ptrue_sampling": ("single", PTRUE_SAMPLING, 6),
    "ptrue_uqlm": ("uqlm_ptrue", UQLM_PTRUE, 4),
    "judge_tfu": ("single", UQLM["true_false_uncertain"], 8),
    "judge_tf": ("single", UQLM["true_false"], 8),
    "judge_continuous": ("single", UQLM["continuous"], 10),
    "judge_likert": ("single", UQLM["likert"], 6),
    "verb_2s": ("two_step", VERB_2S_CONFIDENCE, 10),
    "verb_1s": ("fresh", VERB_1S, 30),
    "ling_1s": ("fresh", LING_1S, 40),
}
# Tasks that also get 5 repeats under the key, 5 salted calls and one unwatermarked call
# (black-box P(True), repeated/expected verbal confidence, salted verdicts, clean verdict).
REPEATED = ("ptrue", "judge_continuous", "judge_likert", "verb_2s")
# Tasks that get only the extra unwatermarked call.
CLEAN_ONLY = ("ptrue_neg", "ptrue_sampling", "judge_tfu", "judge_tf")


def bare_question(item):
    """The question without the dataset instruction around it."""
    if item.get("question"):
        return item["question"]
    text = item["messages"][-1]["content"]
    for marker in ("\n\nQuestion: ", "\n\nProblem: "):
        if marker in text:
            return text.split(marker, 1)[1]
    return text


def originals(path, m):
    """{(id, scheme): (original text, key, [texts of samples 1..m])} from the answer pass
    (variant "fixed": sample 0 is the original response)."""
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("variant", "fixed") == "fixed" and row["sample"] <= m:
                rows.setdefault((row["id"], row["scheme"]), {})[row["sample"]] = (row["text"], row["key"])
    return {k: (v[0][0], v[0][1], [v[i][0] for i in range(1, m + 1) if i in v]) for k, v in rows.items() if 0 in v}


def messages_for(task, item, answer, samples):
    """The chat messages of one reflexive call."""
    kind, template, _ = TASKS[task]
    q, a = bare_question(item), answer.strip()
    if kind == "two_step":
        return [item["messages"][-1], {"role": "assistant", "content": a}, {"role": "user", "content": template}]
    if kind == "fresh":
        return [{"role": "user", "content": template.format(q=q)}]
    if kind == "uqlm_ptrue":  # uqlm passes the full prompt and the response as generated
        return [{"role": "system", "content": UQLM_PTRUE_SYSTEM},
                {"role": "user", "content": template.format(q=item["messages"][-1]["content"], a=answer)}]
    if task.startswith("judge_"):
        return [{"role": "user", "content": template.format(q, a)}]
    return [{"role": "user", "content": template.format(q=q, a=a, s=", ".join(t.strip() for t in samples))}]


def calls_for(task, scheme, key, item_id, m, extras=False):
    """(variant, sample, scheme, key, salt) of every call for one task, question and condition.
    Default: one call, "fixed", under the answer's own condition (the clean answer is judged by
    the clean model, a KGW answer under KGW with the same key, and so on). With extras, REPEATED
    tasks also get m repeats and m salted calls, and under a watermark REPEATED and CLEAN_ONLY
    tasks get one "clean" call without it (the provider's unwatermarked verdict)."""
    calls = [("fixed", 0, scheme, key, None)]
    if not extras:
        return calls
    if scheme is not None and task in REPEATED + CLEAN_ONLY:
        calls.append(("clean", 0, None, 0, None))
    if task in REPEATED:
        calls += [("fixed", i, scheme, key, None) for i in range(1, m + 1)]
        rng = random.Random(f"{key}-{item_id}-{task}")
        used = set()  # final tokens of this prompt's salts, kept pairwise distinct (Algorithm 1)
        calls += [("salted", i, scheme, key, make_salt(rng, used=used)) for i in range(m)]
    return calls


def salted_messages(messages, salt):
    """The same call, with the last user message asking the model to echo `salt` first."""
    last = dict(messages[-1], content=salted(messages[-1]["content"], salt))
    return messages[:-1] + [last]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--answers", required=True, help="the answer pass output for this model and dataset")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", nargs="+", default=["ptrue", "verb_2s"], choices=list(TASKS),
                        help="default: P(True) and verbalised confidence (2S)")
    parser.add_argument("--extras", action="store_true",
                        help="also repeated, salted and clean calls (black-box P(True), salted verdicts)")
    parser.add_argument("--m", type=int, default=5, help="repeats and salted calls with --extras")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=8192)
    args = parser.parse_args()

    from vllm import LLM

    items = {json.loads(line)["id"]: json.loads(line) for line in open(args.prompts, encoding="utf-8") if line.strip()}
    answers = originals(args.answers, args.m)
    llm = LLM(args.model, logits_processors=[WatermarkLogitsProcessor], max_logprobs=args.top_k,
              max_model_len=args.max_model_len, enable_prefix_caching=True, **llm_kwargs(args.model))
    tokenizer = llm.get_tokenizer()
    dataset = Path(args.prompts).stem
    schemes = sorted({s for _, s in answers}, key=lambda s: (s is not None, s or ""))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as out:
        for scheme in schemes:
            prompts, params, settings = [], [], []
            for item_id, item in items.items():
                if (item_id, scheme) not in answers:
                    continue
                answer, key, samples = answers[(item_id, scheme)]
                for task in args.tasks:
                    max_tokens = TASKS[task][2]
                    messages = messages_for(task, item, answer, samples)
                    for variant, i, call_scheme, call_key, salt in calls_for(task, scheme, key, item_id, args.m, args.extras):
                        prompts.append(chat_prompt(tokenizer, salted_messages(messages, salt) if salt else messages,
                                                   args.model, args.thinking))
                        params.append(sampling_params(call_scheme, key=call_key, temperature=args.temperature,
                                                      top_k=args.top_k, max_tokens=max_tokens + (32 if salt else 0),
                                                      detokenize=False))  # text decoded below (CPU bottleneck)
                        settings.append({"id": item_id, "answer_scheme": scheme, "task": task, "variant": variant,
                                         "sample": i, "scheme": call_scheme, "key": call_key, "salt": salt})
            for setting, output in zip(settings, llm.generate(prompts, params)):
                record = record_from_output(output, top_k=args.top_k)
                record["text"] = tokenizer.decode(record["token_ids"], skip_special_tokens=True)
                if setting["salt"]:
                    record["answer_text"] = strip_salt(record["text"], setting["salt"])
                out.write(json.dumps({**setting, "model": args.model, "dataset": dataset,
                                      "temperature": args.temperature, "top_k": args.top_k, **record}) + "\n")
            print(f"{dataset} reflexive {scheme}: {len(settings)} calls written", flush=True)


if __name__ == "__main__":
    main()
