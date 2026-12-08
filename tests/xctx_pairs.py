"""12-02 R6 (Codex proposal 1): frozen pair file for the crossed-context assignment metric M.
gov_report TRAIN split (J reads TEST; LongBench-E gov_report = validation; no verdict task uses gov_report).
Docs shuffled with seed 0; pairs = greedy mutual TF-IDF nearest neighbours (same document type, similar subject).
Per doc: distant prefix P = tokens [0, Lp), local lead-in u = [s-64, s), span y = [s, s+32), s = Lp + 512 (the 448 tokens
between P and u are omitted). Lp balanced 4096 / 12288 over pairs (12288 only for pairs where both docs are long enough)."""
import json, sys, numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
N_PAIRS = 64; GAP = 512; LEAD = 64; SPAN = 32
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B', use_fast=True)
ds = load_dataset('launch/gov_report', 'plain_text', split='train').shuffle(seed=0)
docs = []
for r in ds.select(range(min(1500, len(ds)))):
    ids = tok(r['document'], add_special_tokens=False)['input_ids']
    if len(ids) >= 4096 + GAP + SPAN: docs.append((r['id'], r['document'], ids))
print(f'[pairs] {len(docs)} docs >= {4096 + GAP + SPAN} tokens; >= 12288+: {sum(len(d[2]) >= 12288 + GAP + SPAN for d in docs)}', flush=True)
X = TfidfVectorizer(max_features=50000, stop_words='english', sublinear_tf=True).fit_transform([d[1] for d in docs])
S = (X @ X.T).toarray(); np.fill_diagonal(S, -1)
used = set(); pairs = []
for i, j in sorted(((i, j) for i in range(len(docs)) for j in range(i + 1, len(docs))), key=lambda p: -S[p]):
    if i in used or j in used: continue
    used |= {i, j}; pairs.append((i, j))
    if len(pairs) == 4 * N_PAIRS: break
long_ok = [p for p in pairs if min(len(docs[p[0]][2]), len(docs[p[1]][2])) >= 12288 + GAP + SPAN]
short = [p for p in pairs if p not in long_ok]
n_long = min(len(long_ok), N_PAIRS // 2); chosen = [(p, 12288) for p in long_ok[:n_long]] + [(p, 4096) for p in short[:N_PAIRS - n_long]]
out = []
for (i, j), Lp in chosen:
    rec = dict(Lp=Lp, sim=float(S[i, j]), docs=[])
    for k in (i, j):
        ids = docs[k][2]; s = Lp + GAP
        rec['docs'].append(dict(id=docs[k][0], P=ids[:Lp], u=ids[s - LEAD:s], y=ids[s:s + SPAN]))
    out.append(rec)
json.dump(out, open('save/xctx/pairs.json', 'w'))
print(f'[pairs] wrote {len(out)} pairs: Lp 12288 x {n_long}, 4096 x {len(out) - n_long}; TF-IDF sim median {np.median([r["sim"] for r in out]):.3f}', flush=True)
