"""E-0128 p67 step 1 (gs15 aqrl_main, cwd /SSD/actquant_rloop/E-0128, vllm-venv python): LONG windows + head list.
Windows: same WikiText-2 raw TRAIN stream as p47 (rows joined '\\n\\n', add_special_tokens=True), grid slots of 8192 tokens, 128 slots by seed-0 permutation.
prompt = first 1536 tokens (as p47, prefilled whole), gen_ids = last 6656 (scored; run in stride chunks). Writes p67/traces_L8k.json, items_L8k.json, p67/sub_b0..3.json (32 windows each).
Heads: from p64/gains128.npz (gain, se; widths 3,4,6,8): top 64 by max(|z3|,|z8|) (z = gain/SE) + 32 random from the other 704 (seed 0); p67/heads.json."""
import json, os, numpy as np, torch
from transformers import AutoTokenizer
import pyarrow.parquet as pq
M = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'; tok = AutoTokenizer.from_pretrained(M); L = 8192; NIN = 1536; NWIN = 128
d = {'text': pq.read_table('p67/wt2_train.parquet').column('text').to_pylist()}   # HF Salesforce/wikitext wikitext-2-raw-v1 train parquet (same rows as load_dataset)
ids = tok("\n\n".join(d['text']), return_tensors='pt', add_special_tokens=True).input_ids[0]
n = ids.numel() // L; g = torch.Generator().manual_seed(0); slots = torch.randperm(n, generator=g)[:NWIN].tolist()
tr, it = [], []
for k, s in enumerate(slots):
    w = ids[s * L:(s + 1) * L].tolist(); tr.append(dict(id=f'wt8|{k}', n_in=NIN, n_gen=L - NIN, finish='stop', gen_ids=w[NIN:])); it.append(dict(id=f'wt8|{k}', user='', prompt_ids=w[:NIN]))
json.dump(tr, open('p67/traces_L8k.json', 'w')); json.dump(it, open('p67/items_L8k.json', 'w'))
for h in range(4): json.dump(list(range(h * 32, h * 32 + 32)), open(f'p67/sub_b{h}.json', 'w'))
Z = np.load('p64/gains128.npz'); G, S = Z['gain'], Z['se']; z = np.abs(G / S); zz = np.maximum(z[:, 0], z[:, 3])
top = [int(x) for x in np.argsort(-zz, kind='stable')[:64]]; rest = [h for h in range(768) if h not in set(top)]
rng = np.random.RandomState(0); rnd = sorted(int(x) for x in rng.choice(rest, 32, replace=False))
json.dump(dict(top64=top, rand32=rnd, z_top_min=float(zz[top[-1]]), z_top_max=float(zz[top[0]])), open('p67/heads.json', 'w'))
print(json.dumps(dict(total_tokens=int(ids.numel()), grid_slots=n, slots=slots[:6], top64_z_range=[float(zz[top[-1]]), float(zz[top[0]])], rand32=rnd)))
