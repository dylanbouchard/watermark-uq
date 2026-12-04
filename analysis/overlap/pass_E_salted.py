"""Event E (Prop. 2) recount with the origin positions of the proposition: ALL SALTED POSITIONS.

A salted position of an echoed salted reply is a position after the salt whose window of h
preceding tokens contains at least one salt token. With n salt tokens, these are the h positions
right after the salt: the k separator (whitespace) positions and the first h - k answer positions.
Every such window contains the final salt token.

Everything else is as in pass_v2.py (event E part): h = 4, the same parsing of salt and separator,
the same comparison set (every position of y and of every salted reply of the question and scheme,
echoed or not, salt tokens and separator included, and the reply itself: a hit is a window that
occurs more than once in that multiset), the same distinct-final-token flags and the same columns.

With --check CHECK_FILE.csv.gz it also writes the old count (first h - k answer positions, replies
with k >= h skipped), which must equal pass_v2.py's .E.csv.gz, from the same pass.

Usage: pass_E_salted.py RAW.jsonl.gz TOKENIZER_REPO OUT_FILE.csv.gz [--check CHECK_FILE.csv.gz]"""
import csv, gzip, json, sys
from collections import defaultdict, Counter
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

path, repo, out, h = sys.argv[1], sys.argv[2], sys.argv[3], 4
check = sys.argv[5] if len(sys.argv) > 5 and sys.argv[4] == "--check" else None
tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
dec = lambda ids: tok.decode(ids, skip_special_tokens=False)

G = defaultdict(lambda: {"y": None, "salted": []}); seen = Counter()
for line in gzip.open(path, "rt"):
    r = json.loads(line)
    c = (r["scheme"], r["variant"], r["sample"], r["id"]); dup = seen[c]; seen[c] += 1
    if r["variant"] not in ("fixed", "salted"): continue
    g = G[(str(r["scheme"]), r["id"], dup)]
    pre = r["prompt_ids"][-h:]; ids = r["token_ids"]
    if r["variant"] == "fixed":
        if r["sample"] == 0: g["y"] = {"full": pre + ids}
        continue
    s = {"full": pre + ids, "a0": None, "k": None, "n": None, "salt": r["salt"]}
    if r.get("answer_text") is not None:
        n = next((i for i in range(1, len(ids) + 1) if dec(ids[:i]).lstrip().startswith(r["salt"])), None)
        if n is not None:
            k = 0
            while n + k < len(ids) and dec([ids[n + k]]).strip() == "": k += 1
            s.update(a0=n + k, k=k, n=n)
    g["salted"].append(s)

final_tok = lambda s: s["full"][h + s["n"] - 1]
def dist_tok(g):
    e = [final_tok(s) for s in g["salted"] if s["a0"] is not None]
    return len(set(e)) == len(e)

def origins(s, origin):
    """Indices j into s["full"] of the origin positions (the token at j follows the window full[j-h:j])."""
    if origin == "answer":
        if s["k"] >= h: return None
        return [h + s["a0"] + a for a in range(h - s["k"])]
    first = h + s["n"]                      # first position after the salt
    return list(range(first, first + h))    # full[j-h:j] reaches the final salt token (index first-1) iff j < first + h

def write(out, origin):
  with gzip.open(out, "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scheme", "id", "dup", "n_salted", "n_echo", "dist_tok", "dist_char",
                "pos_n", "pos_hit", "samp_n", "samp_hit", "k_counts"])
    for (scheme, qid, dup), g in G.items():
        if not g["salted"]: continue
        seqs = ([g["y"]] if g["y"] else []) + g["salted"]
        cnt = Counter(tuple(s["full"][j - h:j]) for s in seqs for j in range(h, len(s["full"])))
        pn = ph = sn = sh = 0; kc = Counter()
        for s in g["salted"]:
            if s["a0"] is None: continue
            js = origins(s, origin)
            if js is None: continue
            if origin == "salted":
                assert all(final_tok(s) in s["full"][j - h:j] for j in js)
            kc[s["k"]] += 1; hit = False
            for j in js:
                if j >= len(s["full"]): break
                pn += 1
                if cnt[tuple(s["full"][j - h:j])] > 1: ph += 1; hit = True
            sn += 1; sh += hit
        chars = [s["salt"][-1] for s in g["salted"]]
        w.writerow([scheme, qid, dup, len(g["salted"]), sum(s["a0"] is not None for s in g["salted"]),
                    int(dist_tok(g)), int(len(set(chars)) == len(chars)), pn, ph, sn, sh,
                    ";".join(f"{k}:{v}" for k, v in sorted(kc.items()))])
write(out, "salted")
if check: write(check, "answer")
print("done", path)
