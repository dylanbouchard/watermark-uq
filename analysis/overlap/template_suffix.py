"""Chat-template check: number of fixed prompt tokens after the user message, per model, as the
longest suffix of prompt_ids shared by every salted prompt (salts end in random characters, so the
shared suffix is the template). Usage: template_suffix.py [RESULTS_DIR]"""
import gzip, json, sys
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
RES = sys.argv[1] if len(sys.argv) > 1 else "results"
M = {"Qwen__Qwen3-8B": "Qwen/Qwen3-8B", "google__gemma-4-12B-it": "google/gemma-4-12B-it",
     "meta-llama__Llama-3.1-8B-Instruct": "unsloth/Llama-3.1-8B-Instruct", "microsoft__phi-4": "microsoft/phi-4",
     "nvidia__NVIDIA-Nemotron-Nano-9B-v2": "nvidia/NVIDIA-Nemotron-Nano-9B-v2"}
for ds in ["triviaqa", "nq_open", "popqa", "gsm_plus", "factscore_100w"]:
    for f, repo in M.items():
        tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        ps = [json.loads(l)["prompt_ids"] for l in gzip.open(f"{RES}/{ds}/{f}.jsonl.gz", "rt") if '"salted"' in l]
        n = 0
        while all(len(p) > n for p in ps) and len({tuple(p[-n - 1:]) for p in ps}) == 1: n += 1
        print(ds, f, n, repr(tok.decode(ps[0][-n:], skip_special_tokens=False)))
