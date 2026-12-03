# watermarking

Four text watermarks for language models: KGW, Gumbel, SynthID and DiPmark. The code adds a
watermark while a model writes, and it tests a finished text for that watermark. The model
either runs on our own computer with Hugging Face Transformers, or is a hosted model of the
Together AI API.

## Contents

1. [How watermarking works](#how-watermarking-works)
   - [How a model writes](#how-a-model-writes)
   - [What a watermark is](#what-a-watermark-is)
   - [Green list (KGW)](#green-list-kgw)
   - [Lottery (Gumbel)](#lottery-gumbel)
   - [Coin flips (SynthID)](#coin-flips-synthid)
   - [Secret order (DiPmark)](#secret-order-dipmark)
   - [Side by side](#side-by-side)
2. [Why these four](#why-these-four)
3. [How the code runs](#how-the-code-runs)
4. [Use](#use)
5. [Good to know](#good-to-know)
6. [With vLLM on a GPU](#with-vllm-on-a-gpu)
7. [Through the Together API](#through-the-together-api)
8. [Confidence scores made for watermarked text](#confidence-scores-made-for-watermarked-text)
9. [Words used in the papers](#words-used-in-the-papers)

## How watermarking works

This part starts from zero. It uses one example throughout: the unfinished sentence
"For dinner I will have ___".

### How a model writes

![Picture 1: how a model writes](pictures/1-how-a-model-writes.svg)

A language model writes one *token* at a time. A token is a short piece of text: a word or a
piece of a word. In this example pizza, pasta, rice and soup are one token each. For every
token the model does two things:

1. It gives every possible next token a probability: the chance that this token comes next.
   Here: pizza 50%, pasta 25%, rice 15%, soup 10%.
2. It picks one token at random by these probabilities, like a raffle in which pizza holds 50
   of the 100 tickets.

These numbers are the *token probabilities*. Papers write a token probability as *p*:
"p(pizza) = 0.5" means that the token pizza has a probability of 50%. A real model knows many
thousands of tokens and gives each one a probability; the example keeps four.

### What a watermark is

![Picture 2: what a watermark is](pictures/2-what-a-watermark-is.svg)

A watermark is a hidden pattern in the token choices. It lets the owner of a model check later
whether a text came from that model. It has three parts:

- **A secret key:** a number only the owner knows.
- **A scrambler:** a fixed recipe that takes the key and the last few tokens and returns one
  number between 0 and 1 for every candidate token, for example pizza 0.60, pasta 0.90,
  rice 0.70 and soup 0.95. The numbers look random, but the same key and the same previous
  tokens always give the same numbers.
- **A writer and a checker:** the writer (the model) lets these secret numbers tilt its token
  choice. The checker has the key, works out the same numbers for a finished text and tests
  whether the chosen tokens fit them better than luck allows.

To someone without the key the text looks ordinary. The four watermarks differ only in how the
writer uses the secret numbers.

### Green list (KGW)

![Picture 3: the green list](pictures/3-green-list-kgw.svg)

- **Writer:** at every position the secret numbers mark about a quarter of all tokens as
  "green". Each green token's probability is multiplied by about 7.4, and then all
  probabilities are scaled back so that they add up to 100%.
- **Example:** pasta and soup are green. Pasta rises from 25% to 57.1% and soup from 10% to
  22.8%. Pizza falls from 50% to 15.5% and rice from 15% to 4.6%.
- **Checker:** counts green tokens. Normal text has about 25 green tokens in 100. Watermarked
  text has clearly more, for example 45.

### Lottery (Gumbel)

![Picture 4: the lottery](pictures/4-lottery-gumbel.svg)

- **Writer:** there is no random pick. Each token gets a score, and the token with the highest
  score is written.
- **Score:** take the token's secret number and multiply it by itself as many times as
  "1 ÷ probability" says. Pizza has a probability of 50% and 1 ÷ 0.5 = 2, so its score is
  0.60 × 0.60 = 0.36. Pasta has 25%, so four times: 0.90 × 0.90 × 0.90 × 0.90 = 0.66. Rice
  gets 0.09 and soup 0.60, so pasta wins.
- **Why this is fair:** a number below 1 shrinks each time it is multiplied by itself. The
  secret number of an unlikely token is multiplied many times, so that token wins only when
  its number is very close to 1. Over all possible keys, each token wins exactly as often as
  its probability says.
- **Checker:** looks at the secret numbers of the written tokens. In normal text they are
  spread evenly between 0 and 1. In watermarked text they pile up near 1.
- **Note:** the same key and the same previous tokens always give the same winner.

### Coin flips (SynthID)

![Picture 5: coin flips](pictures/5-coin-flips-synthid.svg)

- **Writer:** the scrambler gives each token a secret coin, heads or tails. Heads tokens gain
  probability and tails tokens lose some.
- **Example, one round:** pasta and rice have heads, and together they hold 40%. The
  probability of every heads token is multiplied by 1.6 (2 − 0.40) and that of every tails
  token by 0.6 (1 − 0.40). Pizza goes from 50% to 30%, pasta from 25% to 40%, rice from 15% to
  24% and soup from 10% to 6%.
- **Repeat:** this is done 30 times, each time with fresh secret coins.
- **Checker:** counts heads among the coins of the written tokens. Normal text gives about
  half heads. Watermarked text gives clearly more.

### Secret order (DiPmark)

![Picture 6: the secret order](pictures/6-secret-order-dipmark.svg)

- **Writer:** the scrambler puts all tokens in a secret order, and their probabilities are
  laid end to end on a line from 0 to 100: soup 0–10, pizza 10–60, rice 60–75, pasta 75–100.
  The first 40 of the line is thrown away, the stretch from 40 to 60 is kept, and the stretch
  from 60 to 100 counts double.
- **Example:** soup lies in the thrown-away part and gets 0%. Pizza keeps only its piece from
  40 to 60, so 20%. Rice and pasta lie in the doubled part and get 30% and 50%.
- **Checker:** counts how many written tokens come from the second half of the secret order.
  Normal text gives about half. Watermarked text gives more.

### Side by side

| Watermark | What the writer does | What the checker counts | Token probabilities unchanged on average over many keys? |
|---|---|---|---|
| Green list (KGW) | Boosts green tokens. | Green tokens (normal: 25 in 100). | No. The dinner probabilities become 44.6%, 26.0%, 17.2% and 12.2%. |
| Lottery (Gumbel) | Writes the token with the highest score. | Secret numbers near 1. | Yes |
| Coin flips (SynthID) | Nudges heads tokens up, over 30 rounds. | Heads (normal: half). | Yes |
| Secret order (DiPmark) | Drops the start of the order and doubles the end. | Tokens from the second half (normal: half). | Yes |

With one key, every watermark changes the token probabilities. The last column asks whether
these changes cancel out when the key is a different one every time.

## Why these four

Uncertainty scores read two things: the token probabilities, and how much repeated answers to
the same prompt differ. A watermark can disturb both. The four were picked because they differ
in exactly these two respects: each stands for one main design, and together they span the
range from mild to extreme.

| Watermark | Why it is in the set |
|---|---|
| KGW (Kirchenbauer et al. 2023) | The baseline that most watermark papers compare against, and the only one of the four that changes the token probabilities even on average over keys. |
| Gumbel (Aaronson 2022) | The extreme case: one key and one prompt always give the same answer, so repeated answers do not differ at all. |
| SynthID (Dathathri et al. 2024) | The one in real use: Google runs it in Gemini, and Anthropic describes Claude's text watermark as a version of it. It also ships with Hugging Face Transformers. |
| DiPmark (Wu et al. 2024) | The mildest of the three that keep the token probabilities on average, to see whether even a gentle watermark matters. With `alpha=0.5` it is the γ-reweight of Hu et al. (2024). |

**Note on Claude.** Anthropic does not publish the key or the settings of Claude's watermark,
so our `SynthID` class is the same kind of method, not a copy of Claude's. Ours looks at the
last 4 tokens and does 30 rounds of coin flips. Source, read in November 2026:
[How Claude's text watermarking works](https://www.anthropic.com/news/claude-text-watermark).

What the set covers:

- **Changed token probabilities.** KGW shifts them even on average over keys. The other three
  keep them on average over keys ("unbiased") and change them only for a given key.
- **Less variety under one key.** The three unbiased ones form a ladder: for a given key,
  DiPmark removes a small part of the randomness of the next-token choice, SynthID most of it
  and Gumbel all of it. KGW can lower or raise it.
- **One simple pattern.** In all four, the key and the last few tokens decide how the token
  probabilities change. So each is a few lines on the same hash, runs through the same
  generation path and has a simple test.

Left out to keep the code short: variants of these designs (Unigram, SWEET, GumbelSoft) and
watermarks that need an extra model or a slow test (SIR, SemStamp, EXP-edit). A new watermark
of the same pattern is one class with `reweight` and `test` in `schemes.py`.

## How the code runs

**Where it runs.** On a computer we control, with the model loaded by Hugging Face
Transformers. The watermark has to step in every time the model picks a token, so the model
runs in the same place as this code. (For hosted models, which we ask for one token at a time
instead, see [Through the Together API](#through-the-together-api).)

- The first run downloads the model files from the Hugging Face Hub. After that they are read
  from disk. Some models, such as Meta's Llama, need an access approval on the Hub first.
- A small model such as Qwen3-0.6B runs on a laptop. Larger models need a graphics card (GPU);
  a free Kaggle or Colab notebook has one.
- So far the code has been run on a Mac with Qwen3-0.6B.

**Writing an answer** (`generate`). The model writes one token at a time. For every token:

1. The model reads the text so far and gives every token it knows a probability.
2. The temperature is applied, and only the `top_k` most likely tokens stay as candidates
   (50 by default).
3. The key and the last few tokens are scrambled into secret numbers for these candidates
   (`hashing.py`).
4. The watermark changes the candidates' probabilities with these numbers (`reweight` in
   `schemes.py`).
5. One candidate is drawn at random by the new probabilities and added to the text.

This repeats until the answer is complete. With `scheme=None`, steps 3 and 4 are skipped,
which gives the same model without a watermark.

**Checking a text** (`detect`). This needs the key and the text, but not the model:

1. For every token of the answer, the secret numbers are worked out again from the key and the
   tokens before it.
2. The watermark adds up its evidence, for example the number of green tokens for KGW.
3. The result is compared with what a text without the watermark would give. This gives a
   z-score and a p-value, see [Words used in the papers](#words-used-in-the-papers).

**Files.**

| File | What is in it |
|---|---|
| `hashing.py` | The scrambler: the keyed hash that all secret numbers come from. |
| `schemes.py` | The four watermarks. Each one changes the token probabilities (`reweight`) and tests a text for the watermark (`detect`). |
| `processor.py` | `WatermarkProcessor` and `generate`, which plug a watermark into the model's own `generate`. |
| `together.py` | The same watermarks for a hosted model of the Together AI API, one token per call. |
| `vllm_backend.py` | The same watermarks inside vLLM, for fast runs on a GPU. |
| `records.py` | `Generation` and `Step`: what every backend returns and every scorer reads. |
| `scorers.py` | The confidence scores of the paper that exist only because of the watermark. |
| `pictures/` | The pictures on this page. |

## Use

Run from the repository root with `PYTHONPATH=src`.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from watermarking import KGW, generate

name = "Qwen/Qwen3-0.6B"  # any causal language model
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name)

inputs = tok("The history of the bicycle began", return_tensors="pt")
prompt_len = inputs["input_ids"].shape[1]

scheme = KGW()  # or Gumbel(), SynthID(), DiPmark(); None means no watermark
out = generate(model, inputs, scheme, key=42, temperature=1.0, top_k=50, max_new_tokens=150)

print(tok.decode(out[0, prompt_len:], skip_special_tokens=True))
print(scheme.detect(42, out[0], prompt_len))  # {"z": ..., "p": ..., "n": ...}
```

A large `z` and a small `p` mean that the text carries the watermark of that key. Without a
watermark, or with the wrong key, `z` is around 0. Here `p` is the p-value of the test, not a
token probability; see [Words used in the papers](#words-used-in-the-papers).

## Good to know

- **Inputs.** `inputs` is the dict a tokenizer returns (`input_ids` and `attention_mask`). For
  a chat model, get it from `tok.apply_chat_template(messages, add_generation_prompt=True,
  return_tensors="pt", return_dict=True)`.
- **Order of sampling.** Temperature, then top-k, then the watermark, then the random draw.
  `generate` switches off the model's own sampling defaults (temperature, top-k, top-p,
  repetition penalty), so only the settings you pass apply. `scheme=None` is the unwatermarked
  baseline through exactly the same path.
- **Keys.** `key` is one integer for the whole batch, or a tensor with one key per row, for
  example `key=torch.arange(8)` with `num_return_sequences=8`. With one shared key, Gumbel
  returns the same answer to the same prompt every time; the other three still vary.
- **Repeated contexts.** SynthID and DiPmark leave a step unwatermarked when its last 4 tokens
  were already the context of an earlier step of the same answer, as both papers do. Detection
  skips those steps too.
- **Detection.** Pass the whole row (prompt and answer) plus `prompt_len`, so the first answer
  tokens have their context. In a batch, first cut off the padding after the end of an answer:

  ```python
  answer = row[prompt_len:]
  answer = answer[answer != tok.pad_token_id]
  scheme.detect(key, torch.cat([row[:prompt_len], answer]), prompt_len)
  ```
- **Token probabilities.** `generate(..., output_scores=True, return_dict_in_generate=True)`
  returns the watermarked log-probabilities of every step in `.scores`.
- **Tests.** `python -m pytest tests` from the repository root.

## With vLLM on a GPU

`vllm_backend.py` runs the four watermarks inside vLLM, the fast inference engine, for the
main experiments on a rented GPU. It is the same method as `processor.py`, step for step:
temperature, then the 50 most likely tokens, then the watermark, then the draw. The tests
check that it gives the same probabilities as `processor.py` on the same model output.

It is written for **vLLM 0.34.0** (16 November 2026). vLLM changed how custom logits
processors work in 2026, so pin this version. vLLM does not run on a Mac GPU, so the code has
only been tested here against stand-ins for vLLM's batch state. Run `--check` (below) once on
the GPU machine before the real runs.

```bash
pip install vllm==0.34.0
PYTHONPATH=src python scripts/run_vllm.py --model meta-llama/Llama-3.1-8B-Instruct --check
PYTHONPATH=src python scripts/run_vllm.py --model meta-llama/Llama-3.1-8B-Instruct \
    --prompts prompts.jsonl --out out.jsonl --schemes none KGW DiPmark Gumbel SynthID --n 11
```

`--check` prints the detector's z for every watermark with the right key, a wrong key and no
watermark, and whether Gumbel with one key repeats itself. `out.jsonl` has one line per answer:
its settings and the full `Generation` (token ids, and p and q for every token), so the
scorers run later without the model:

```python
import json
from watermarking.records import Generation
from watermarking import scorers

for line in open("out.jsonl"):
    row = json.loads(line)
    gen = Generation.from_dict(row["generation"])
    scorers.cs_min(gen), scorers.lnsp_centred(gen)
```

In your own code:

```python
from vllm import LLM
from watermarking.vllm_backend import WatermarkLogitsProcessor, sampling_params, to_generation

llm = LLM("meta-llama/Llama-3.1-8B-Instruct", logits_processors=[WatermarkLogitsProcessor],
          max_logprobs=50)
params = sampling_params("SynthID", key=42, temperature=1.0, max_tokens=200)  # or None: no watermark
outputs = llm.generate(prompts, params)
gens = [to_generation(o, "SynthID", key=42) for o in outputs]
```

- **One engine, many settings.** The watermark, key and temperature are set per request, so
  watermarked and unwatermarked requests and different keys can share one batch. A list of
  `sampling_params`, one per prompt, gives each answer its own key.
- **vLLM's own sampling settings stay neutral.** Our processor applies the temperature and
  top-k itself, before the watermark. `sampling_params` sets vLLM's temperature to 1 and turns
  its top-k, top-p, min-p and penalties off; the processor refuses a watermarked request that
  changes them.
- **p and q.** vLLM returns the model's 50 most likely tokens with their log-probabilities
  from before our processor. `to_generation` rebuilds p from them and q with the same function
  the processor uses.
- **Not supported:** speculative decoding.
- **As a server:** `vllm serve <model> --logits_processors
  watermarking.vllm_backend:WatermarkLogitsProcessor --max-logprobs 50`, with `src` on the
  Python path; each request then carries the fields of `sampling_kwargs(...)` (the watermark
  settings go in `"vllm_xargs"`).

## Through the Together API

`together.py` runs the same four watermarks on a hosted model, with no model on our own
computer. A hosted model picks its tokens itself, so we take that step over:

1. We ask the API for one token only and read the token probabilities of its 20 most likely
   candidates.
2. The watermark changes these probabilities (the same `reweight` as above) and we draw the
   token ourselves.
3. We add the token to the text and ask again.

Wu et al. (2024) watermark GPT-4 in the same way in their DiPmark paper. Needs
`pip install requests jinja2` and the API key in `TOGETHER_API_KEY`.

```python
from watermarking import KGW
from watermarking.together import TogetherLM, detect, generate, generate_many

lm = TogetherLM("thinkingmachines/Inkling-2-Small", cache_path="cache.db")
prompt = lm.chat_prompt([{"role": "user", "content": "Who was George Eliot?"}])

scheme = KGW()  # or Gumbel(), SynthID(), DiPmark(); None means no watermark
out = generate(lm, prompt, scheme, key=42, temperature=1.0, max_new_tokens=200)

print(out.text)
print(detect(scheme, 42, out.tokens))  # {"z": ..., "p": ..., "n": ...}
print(out.logprobs("clean"), out.logprobs("wm"))  # the drawn tokens under p and under q

# Ten more answers to the same prompt: with the same key, or with a new key for each.
same_key = generate_many(lm, [prompt] * 10, scheme, keys=42)
new_keys = generate_many(lm, [prompt] * 10, scheme, keys=list(range(100, 110)))
```

`out.steps` holds, for every token, the candidates with their probabilities before the
watermark (p) and after it (q).

**What differs from the Hugging Face path.** Three things, all forced by the API:

- **Top 20, not top 50.** The API returns at most 20 candidates per token.
- **Token ids.** The API returns each token as text, not as a number, so the scrambler uses a
  number computed from that text.
- **First tokens.** We do not know the tokens of the prompt. The "last few tokens" of the
  first tokens of an answer are therefore filled up with zeros, as Google's SynthID code does.
  With one key, the first token of every answer gets the same secret numbers, whatever the
  prompt.

**Models.** The six cheapest models (16 November 2026) that return 20 candidates per token
without a rented endpoint. Most other Together models return 5 or are not available per call.
All six can reason before they answer; we switch that off, so that the answer starts at once.

| Model | $ per 1M input tokens | Same prompt as Together's chat endpoint? | Difference between two calls | Choice per token |
|---|---|---|---|---|
| `thinkingmachines/Inkling-2-Small` | 0.30 | yes | up to 0.19 | 0.79 |
| `ricursive-ai/Ripple-65B-Preview` | 0.20 | yes, plus an empty thinking block (the chat endpoint cannot switch its reasoning off) | up to 0.03 | 0.59 |
| `elorian-labs/glimpse-1.0` | 0.60 | yes | up to 0.10 | 0.57 |
| `MiniMaxAI/MiniMax-M3.1-Flash` | 0.15 | no: the published template has a different system text (208 against 181 tokens) | up to 0.18 | 0.34 |
| `zai-org/GLM-5.3-Flash` | 0.15 | yes | up to 0.23 | 0.31 |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` | 0.30 | yes | up to 0.31 | 0.13 |

- *Same prompt:* our text prompt has as many tokens as the chat endpoint's own prompt with
  reasoning off (plus the one or two tokens we add to skip the reasoning). When the most
  likely token is always taken, both give the same answer, or answers that part where two
  candidates are almost equally likely (see the next column).
- *Difference between two calls:* Together does not always return the same probabilities for
  the same text. The number is the largest share of probability that sat on different tokens
  in two calls (total-variation distance), over all our checks.
- *Choice per token:* the entropy of p in nats, on average over a 200-token biography without
  a watermark. 0 means that one candidate has all the probability.

`python scripts/check_together.py` repeats these checks and runs every watermark on every
model. It makes about 10,000 calls and costs about half a dollar.

**How strong the watermark is.** A watermark can only act where the model has a choice, and
these models rarely have one: on the biography, between 46% and 86% of the tokens had a
candidate above 90%. The z-scores of one 200-token answer per model and watermark, with the
right key:

| Model | KGW | DiPmark | Gumbel | SynthID |
|---|---|---|---|---|
| Inkling-2-Small | 5.4 | 3.5 | 8.3 | 6.7 |
| Ripple-65B-Preview | 3.0 | 3.1 | 10.7 | 5.9 |
| glimpse-1.0 | −0.2 | 1.9 | 4.0 | 4.2 |
| MiniMax-M3.1-Flash | 1.1 | 1.3 | 7.1 | 3.2 |
| GLM-5.3-Flash | 0.3 | 1.6 | 0.5 | 1.3 |
| DeepSeek-V4.1-Flash-1017 | 0.0 | 0.1 | −0.8 | −0.6 |

With a wrong key or without a watermark, z stayed between −2.3 and 1.5 in all 48 tests. These
are single answers, and z changes by a few points from one answer to the next: KGW on
GLM-5.3-Flash gave 0.3, 3.0 and 4.9 in three runs. The numbers of green tokens matched what
the recorded probabilities predict (for example 81 counted, 74 expected, 50 by luck), so a low
z here comes from the model's lack of choice, not from the code. On DeepSeek-V4.1-Flash-1017 a
200-token answer carries almost no watermark.

**Good to know.**

- **Cache.** `TogetherLM` remembers the candidates for every text it has asked about, and with
  `cache_path` it keeps them in a file. This is needed, not only cheaper: because two calls
  can differ, Gumbel with one key would otherwise not always repeat its answer. With the
  cache it did, on all six models. Use one cache file per project, so that a run can be
  repeated and continued.
- **Cost.** One call per token, and every call sends the whole text so far. A 200-token answer
  to a short prompt sent about 25,000 input tokens (half a cent to two cents), and 60,000 on
  MiniMax, whose template starts with a long system text. The cost grows with the square of
  the answer length.
- **Temperature.** The API reports the model's own probabilities (temperature 1); we checked
  that they match how often the API itself picks each token. `generate` applies the
  temperature, then the watermark, then draws.
- **End of the answer.** The answer ends when a stop token is drawn. `out.tokens` includes it,
  `out.text` does not.
- **Checking a text.** `detect` needs the tokens as they were drawn (`out.tokens`), so save
  them. The API cannot split a finished text into tokens.
- **Other models.** `TogetherLM(model)` reads the model's chat template from the Hugging Face
  Hub; `template`, `template_kwargs`, `suffix` and `stop` set it by hand. Run
  `python scripts/check_together.py --models <name>` on a new model before using it, and
  pass `top_k=5` (to `TogetherLM` and to `generate`) for a model that returns only 5.
- **Candidates that are half a character.** A token that is only part of a character (as
  happens inside emoji and some scripts) cannot be added to a text prompt, so it is never a
  candidate.

## Confidence scores made for watermarked text

`scorers.py` has the confidence scores from the paper's methods section and Appendix E that
exist only because of the watermark. The usual ones (semantic entropy, P(True), claim
graphs, ...) come from UQLM. Every score is a confidence: higher means "more likely right".
Most take the `Generation` that `together.generate` returns, which keeps p and q for every
token. A score that compares two texts takes the comparison as a function, for example an
entailment probability from UQLM: `entail(premise, hypothesis) -> number between 0 and 1`.

| Who can use it | Function | What it does |
|---|---|---|
| Provider (key and p) | `survival`, `cs_min`, `cs_avg`, `cs_span` | Counterfactual survival: the chance that the model without a watermark would have written the same token. Low where the watermark pushed a token through. |
| | `bias`, `lnsp_centred`, `sp_centred`, `mtp_centred` | Token-probability scores with the extra surprise that the watermark adds on average subtracted. |
| | `leverage`, `leverage_mean`, `leverage_min` | Averages and minima that discount the tokens the watermark could move most. |
| | `invert_kgw`, `green_masks` | KGW only: p from q and the key. |
| | `importance_weights`, `weighted_mean`, `effective_sample_size` | KGW only: weights that make watermarked samples count as clean ones in a consistency score. |
| | `resample_sentence`, `pcr` | Keep the answer up to a claim's sentence, write that sentence again without the watermark, and check whether the new sentences support the claim. |
| Verifier (detector) | `dec` | Detection-evidence confidence: strong watermark evidence in a span means that the model had many choices there, so low confidence. Needs no probabilities. |
| User (text only) | `duplicate_rate` | Is the key reused? Share of identical answers to one prompt. |
| | `make_salt`, `salted`, `strip_salt` | Echoed salts: the model starts each sample with a random code, which gives each sample its own watermark randomness. |
| | `log_odds`, `antisymmetric_ptrue` | P(True) asked as "correct?" and "incorrect?", so that KGW's shift cancels. |
| | `salted_unit_answers`, `unit_agreement` | Per claim: a question about it, answered several times with salts; the claim's confidence is the agreement. |
| | `faithful_claims` | Drop claims that the answer does not support (for a watermarked claim extractor). |
| Post-hoc watermark | `rewrite_fidelity` | Confidence of the matching claim in the clean draft, scaled by how well the two claims agree. |
| Any | `fit_worst_case` | Combines scores with a logistic regression that minimises the loss of the worst watermark condition. |

```python
from watermarking import KGW, scorers
from watermarking.together import TogetherLM, generate

lm = TogetherLM("thinkingmachines/Inkling-2-Small", cache_path="cache.db")
prompt = lm.chat_prompt([{"role": "user", "content": "Who was George Eliot?"}])
out = generate(lm, prompt, KGW(), key=42, max_new_tokens=200)

scorers.cs_min(out), scorers.lnsp_centred(out), scorers.dec(KGW(), 42, out.tokens)
```

`dec` gives 0.5 for a span with no token left to test. Each scheme in `schemes.py` now also
gives its per-token evidence (`token_evidence`) and the mean and variance of that evidence
in text without the watermark (`null`); `dec` adds these up exactly as `detect` does.

## Words used in the papers

- **Token:** the piece of text a model writes in one step: a word or a piece of a word.
- **Token probability, or p:** the chance that a token comes next, as the model computes it.
  The probabilities of all tokens add up to 100%. It is a different thing from the p-value
  below.
- **Temperature and top-k:** two common settings for the random pick. A temperature above 1
  makes the token probabilities more even, and one below 1 makes them less even. Top-k keeps
  only the k most likely tokens.
- **Key:** the secret number.
- **Hash or PRF:** the scrambler.
- **Seed:** what the scrambler makes from the key and the last few tokens, before it turns it
  into one number per candidate.
- **Context width:** how many previous tokens go into the scrambler: 1 for KGW and 4 for the
  other three.
- **γ (gamma) and δ (delta):** KGW's two settings. `gamma=0.25` is the share of all tokens
  that is green. `delta=2.0` is the size of the boost; it multiplies a green token's
  probability by about 7.4.
- **Unbiased or distortion-free:** averaged over many keys, the token probabilities stay as
  the model had them.
- **z-score:** how far the checker's count is above what text without the watermark gives,
  measured in typical luck swings. 45 green tokens in 100 instead of 25 is a z-score of 4.6.
  Luck alone gets above 4 about once in 30,000 texts.
- **p-value:** the chance that a text without the watermark scores this high by luck.
