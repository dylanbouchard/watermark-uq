"""One pass over a raw generation file (results/<dir>/<model>.jsonl.gz), writing per-question
counts so that every aggregate (pooled, per model, bootstrap, subsets) is computed downstream.

Outputs, for OUT_PREFIX:
  OUT_PREFIX.salt.json   salt statistics for 2.6 (length, separator k, merges, echo, shared final token)
  OUT_PREFIX.E.csv.gz    per question and scheme: event E counts and the distinct-final-token flags
  OUT_PREFIX.O.csv.gz    per question, scheme, sample set and answer-position bin: overlap counts

Event E (Prop. 2). For each echoed salted reply with measured separator count k < h, the covered
positions are its first h - k answer positions. A covered position counts as a hit if its h
preceding tokens also precede ANY other position generated under the key for that question:
every position of y, every position of every salted reply (echoed or not, salt tokens and
separator included), and every other position of the same reply. Fixed-key and fresh-key
samples are not part of the salted procedure and are excluded. Windows of the first h generated
tokens include the last prompt tokens (chat-template tail).

Distinct final tokens. dist_tok = the final salt tokens of the echoed replies of the question are
pairwise distinct (Algorithm 1 as stated). dist_char = the last characters of all drawn salts are
pairwise distinct (what the fixed make_salt enforces, which implies dist_tok).

Overlap (2.2). For sample set V in {fixed, fresh, salted}, every answer position p (1-based) with
p > h is counted if its h preceding answer tokens also precede an answer position of y or of
another sample in V. Positions are binned as 5-20, 21-50 and 51+. Answer tokens of a salted
reply start after the salt and separator, and non-echoed salted replies are excluded.

Usage: pass_v2.py RAW.jsonl.gz TOKENIZER_REPO OUT_PREFIX   (h = 4)"""
import csv, gzip, json, sys, statistics
from collections import defaultdict, Counter
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

path, repo, out, h = sys.argv[1], sys.argv[2], sys.argv[3], 4
tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
dec = lambda ids: tok.decode(ids, skip_special_tokens=False)
BINS = [(5, 20, "5-20"), (21, 50, "21-50"), (51, 10**9, "51+")]
binof = lambda p: next(b for lo, hi, b in BINS if lo <= p <= hi)

G = defaultdict(lambda: {"y": None, "fixed": [], "fresh": [], "salted": []}); seen = Counter()
for line in gzip.open(path, "rt"):
    r = json.loads(line)
    c = (r["scheme"], r["variant"], r["sample"], r["id"]); dup = seen[c]; seen[c] += 1
    g = G[(str(r["scheme"]), r["id"], dup)]
    pre = r["prompt_ids"][-h:]; ids = r["token_ids"]
    if r["variant"] == "fixed" and r["sample"] == 0:
        g["y"] = {"full": pre + ids, "a0": 0}
    elif r["variant"] in ("fixed", "fresh"):
        g[r["variant"]].append({"full": pre + ids, "a0": 0})
    elif r["variant"] == "salted":
        s = {"full": pre + ids, "a0": None, "k": None, "n": None, "merged": False, "salt": r["salt"]}
        if r.get("answer_text") is not None:
            n = next((i for i in range(1, len(ids) + 1) if dec(ids[:i]).lstrip().startswith(r["salt"])), None)
            if n is not None:
                k = 0
                while n + k < len(ids) and dec([ids[n + k]]).strip() == "": k += 1
                s.update(a0=n + k, k=k, n=n, merged=len(dec(ids[:n]).lstrip()) > len(r["salt"]))
        g["salted"].append(s)
ans = lambda s: s["full"][h + s["a0"]:]

# --- salt statistics (all schemes), as in a22_a26_pass.py
S = [s for g in G.values() for s in g["salted"]]
echo = [s for s in S if s["a0"] is not None]
final_tok = lambda s: s["full"][h + s["n"] - 1]
def dist_tok(g):
    e = [final_tok(s) for s in g["salted"] if s["a0"] is not None]
    return len(set(e)) == len(e)
groups = [g for g in G.values() if any(s["a0"] is not None for s in g["salted"])]
json.dump({"file": path, "salted": len(S), "echoed": len(echo), "echo_rate": len(echo) / max(len(S), 1),
           "salt_tokens_median": statistics.median(s["n"] for s in echo) if echo else None,
           "salt_tokens_min": min((s["n"] for s in echo), default=None),
           "salt_tokens_max": max((s["n"] for s in echo), default=None),
           "k_counts": dict(Counter(s["k"] for s in echo)),
           "merge_rate": sum(s["merged"] for s in echo) / max(len(echo), 1),
           "shared_final_rate": sum(not dist_tok(g) for g in groups) / max(len(groups), 1)},
          open(out + ".salt.json", "w"))

# --- event E and distinct flags, per question
with gzip.open(out + ".E.csv.gz", "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scheme", "id", "dup", "n_salted", "n_echo", "dist_tok", "dist_char",
                "pos_n", "pos_hit", "samp_n", "samp_hit", "k_counts"])
    for (scheme, qid, dup), g in G.items():
        if not g["salted"]: continue
        seqs = ([g["y"]] if g["y"] else []) + g["salted"]
        cnt = Counter(tuple(s["full"][j - h:j]) for s in seqs for j in range(h, len(s["full"])))
        pn = ph = sn = sh = 0; kc = Counter()
        for s in g["salted"]:
            if s["a0"] is None or s["k"] >= h: continue
            kc[s["k"]] += 1; hit = False
            for a in range(h - s["k"]):
                j = h + s["a0"] + a
                if j >= len(s["full"]): break
                pn += 1
                if cnt[tuple(s["full"][j - h:j])] > 1: ph += 1; hit = True
            sn += 1; sh += hit
        chars = [s["salt"][-1] for s in g["salted"]]
        w.writerow([scheme, qid, dup, len(g["salted"]), sum(s["a0"] is not None for s in g["salted"]),
                    int(dist_tok(g)), int(len(set(chars)) == len(chars)), pn, ph, sn, sh,
                    ";".join(f"{k}:{v}" for k, v in sorted(kc.items()))])

# --- overlap, per question, sample set and position bin
with gzip.open(out + ".O.csv.gz", "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scheme", "id", "dup", "V", "bin", "n", "hit"])
    for (scheme, qid, dup), g in G.items():
        if not g["y"]: continue
        ya = ans(g["y"])
        ywin = Counter(tuple(ya[j - h:j]) for j in range(h, len(ya) + 1))
        for V in ("fixed", "fresh", "salted"):
            samples = [ans(s) for s in g[V] if s["a0"] is not None]
            wins = [Counter(tuple(a[j - h:j]) for j in range(h, len(a) + 1)) for a in samples]
            acc = defaultdict(lambda: [0, 0])
            for i, a in enumerate(samples):
                others = ywin.copy()
                for jj, wn in enumerate(wins):
                    if jj != i: others.update(wn)
                for j in range(h, len(a) + 1):     # window a[j-h:j] precedes answer position j + 1
                    b = acc[binof(j + 1)]; b[0] += 1; b[1] += tuple(a[j - h:j]) in others
            for b, (n, hit) in acc.items():
                w.writerow([scheme, qid, dup, V, b, n, hit])
print("done", path)
