# Take It with a Grain of Salt: When Watermarking Undermines Uncertainty Quantification for LLMs

Paper: [arXiv:2612.06243](https://arxiv.org/abs/2612.06243)

Code to reproduce the experiments of the paper.

- `src/watermarking/`: the five text watermarks used in the paper (KGW, DiPmark, SynthID, Gumbel-max, GumbelSoft), a vLLM logits processor that applies them during generation, echoed-salt prompting, and the watermark-specific confidence scores. See [`src/watermarking/README.md`](src/watermarking/README.md) for an illustrated introduction.
- `scripts/`: the pipeline, from building the prompt files through watermarked generation, grading and uncertainty scoring to AUROC, bootstrap intervals and PRR.
- `analysis/`: the commercial-API experiments (GPT-6-luna, Grok-4.20) and the token-overlap analysis of the appendix.
- `data/`: the pinned prompts for claim decomposition and reflexive scoring. The question files are built by `scripts/make_prompts.py`.
- `tests/`: unit tests for the watermarks, the vLLM backend, the scorers and the ablation code.

## Setup

Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src pytest -q          # no GPU needed
```

Generation and the teacher-forced and reflexive passes need a GPU and vLLM 0.34.0 (`pip install -r requirements-gpu.txt`). The processor in `src/watermarking/vllm_backend.py` is written against that version's logits-processor interface. Llama-3.1-8B-Instruct and Gemma 4 are gated on the Hugging Face Hub and need `HF_TOKEN`.

API keys are read from the environment (or a git-ignored `.env` file): `GEMINI_API_KEY` for the judge and claim decomposition, `OPENAI_API_KEY` for GPT-6-luna, and an xAI key passed with `--key-name` for Grok.

All scripts run from the repository root with `PYTHONPATH=src`.

## Pipeline

The study runs five open-weight models (Llama-3.1-8B-Instruct, Qwen3-8B, Gemma-4-12B-it, Phi-4, Nemotron-Nano-9B-v2) on four short-form datasets and FActScore biographies, each without a watermark and under every scheme.

1. **Prompt files.** A fixed random sample (seed 0) of each dataset, downloaded from the Hugging Face Hub:
   ```bash
   python scripts/make_prompts.py --dataset triviaqa --n 1000 --out data/triviaqa_1000.jsonl
   python scripts/make_prompts.py --dataset nq_open  --n 1000 --out data/nq_open_1000.jsonl
   python scripts/make_prompts.py --dataset popqa    --n 1000 --out data/popqa_1000.jsonl
   python scripts/make_prompts.py --dataset gsm_plus --n 1000 --out data/gsm_plus_1000.jsonl
   python scripts/make_prompts.py --dataset factscore --n 500 --words 100 --out data/factscore_100w.jsonl
   ```
   The FActScore references are the entities' current English Wikipedia articles, so a later run fetches newer revisions than the paper used. The revision ids are recorded in each row's `meta`.
2. **Generation (GPU).** For all datasets of the paper (the script's default covers only NQ-Open, PopQA and GSM-Plus):
   ```bash
   DATASETS="triviaqa:64 nq_open:64 popqa:64 gsm_plus:32 factscore_100w:256" bash scripts/run_all.sh results
   ```
   Each entry is `dataset:max_new_tokens`. Per model, this runs `run_vllm.py` (the original response plus five fixed-key, five fresh-key and five echoed-salt samples per question and condition, temperature 1, top-k 50, key 42) and `run_reflexive.py` (the model judges its own answer). Adding `tf` to `STAGES` also runs `run_teacher_forced.py` (full-vocabulary statistics). GumbelSoft was run afterwards with `SCHEMES=GumbelSoft` into `results/gumbelsoft/` and merged with `merge_gumbelsoft.py`. FActScore per-sentence salts use `run_persent.sh` and `topup_persent.py`.
3. **Grading.** `export_results.py --text-only` writes `results/<dataset>/table/text.jsonl.gz`, and `grade_tables.py --dataset <dataset> --judge gemini-3.5-flash-lite` labels every original response with the Gemini judge (prompt and parser in `grade_gemini.py`).
4. **Scoring.** `score_uq.py --dataset <dataset>` computes every confidence score (single-generation scores from p and q, consistency scores per sample set, watermark-specific scores), and `score_reflexive.py` adds verbalized confidence and P(True). `export_results.py` then writes `results/<dataset>/table/scores.parquet`, and `auroc_tables.py` computes AUROC per model, scheme and scorer.
5. **Statistics.** `bootstrap_ci.py` gives the paired bootstrap intervals over questions for the mean change in AUROC, and `compute_prr_ci.py` the prediction rejection ratio with the same resamples.
6. **Long form.** `decompose_claims.py` splits each biography into claims with the pinned prompt, `grade_claims.py` checks each claim against the Wikipedia article, `claim_nli.py` and `run_claim_reflexive.py` compute claim-level scores, and `claim_auroc.py`, `claim_reflexive_auroc.py` and `score_claims.py` give claim-level AUROC.
7. **Commercial APIs.** `run_openai.py` samples clean and echoed-salt responses (for Grok, `--base-url https://api.x.ai/v1 --reasoning-effort ''`). The watermark is switched on or off in the provider's project settings, so watermarked and unwatermarked runs use separate keys. `score_api_model.py` grades and scores them, and `analysis/api_gpt/analyze.py` and `analysis/api_grok/analyze.py` compute AUROC, bootstrap intervals and repetition statistics.
8. **Ablations.** `run_ablation.py` draws the reference samples of each ablation arm (prompt-only against echoed salts, salt length, watermark strength), and `score_ablation.py` scores them.
9. **Grader validation.** `sample_human_validation.py` draws 400 responses for annotation, and `analyze_human_validation.py` computes agreement between the judge and two annotators.
10. **Token overlap and event E.** `analysis/overlap/regenerate_all.sh results` counts shared watermark contexts in the raw generations.

## Data

The prompt files are samples of TriviaQA, Natural Questions (NQ-Open), PopQA, GSM-Plus and FActScore, each distributed under its own license.

## License

Apache 2.0, see [LICENSE](LICENSE).
