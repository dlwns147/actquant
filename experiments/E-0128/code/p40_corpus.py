"""E-0128 p40 (c) corpora (gs15 aqrl_main, cwd E-0128, E-0067 env python): two new calibration samples, 32 x 2048 tokens.
wiki_s1: WikiText-2 train, torch.Generator seed 1 (p35/E-0118 used seed 0), 32 starts x 2048.
mathall: same p35 MATH-train generations (p35/gen/A0_w16_pm.jsonl, items_cal order), capped ones INCLUDED (first 2048 tokens of prompt+answer), too-short (<2048) excluded, first 32 in order.
Writes p40/calib_wikis1_ids.pt, p40/calib_mathall_ids.pt, p40/corpus40_stats.json"""
import json, os, torch
from transformers import AutoTokenizer
M = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'; tok = AutoTokenizer.from_pretrained(M); L = 2048; os.makedirs('p40', exist_ok=True)
tmpl = lambda u: tok(tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
items = json.load(open('p35/items_cal.json')); rows = {}
for l in open('p35/gen/A0_w16_pm.jsonl'):
    r = json.loads(l); rows[r['id']] = r
ids, used, nc, short = [], [], 0, []
for x in items:
    r = rows.get(x['id'])
    if r is None: continue
    p = tmpl(x['user']); assert len(p) == r['n_in']
    if len(p) + len(r['gen_ids']) < L: short.append(x['id']); continue
    if len(ids) == 32: break
    capped = (r['finish'] != 'stop') or r['hit_cap']; nc += capped
    ids.append((p + r['gen_ids'])[:L]); used.append(dict(id=x['id'], capped=bool(capped)))
assert len(ids) == 32, len(ids)
old = json.load(open('p35/corpus_stats.json')); oldids = set()
torch.save(torch.tensor(ids), 'p40/calib_mathall_ids.pt')
o = torch.load('p35/calib_math_ids.pt'); same = sum(any(torch.equal(a, torch.tensor(b)) for b in ids) for a in o)
from datasets import load_dataset
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
w = tok(text, return_tensors="pt").input_ids[0]; g = torch.Generator().manual_seed(1)
starts = torch.randint(0, len(w) - L, (32,), generator=g); W = torch.stack([w[s:s + L] for s in starts.tolist()]); torch.save(W, 'p40/calib_wikis1_ids.pt')
w0 = torch.load('p35/calib_wiki_ids.pt'); st0 = old['wiki_starts']
st = dict(mathall_n_capped=nc, mathall_n_noncapped=32 - nc, mathall_used=used, mathall_short_skipped=short, mathall_seqs_shared_with_p35_math=same, p35_math_n=32, wikis1_starts=starts.tolist(), wikis1_overlapping_starts_with_seed0=sum(1 for s in starts.tolist() for t in st0 if abs(s - t) < L))
json.dump(st, open('p40/corpus40_stats.json', 'w')); print(json.dumps({k: v for k, v in st.items() if k not in ('mathall_used', 'wikis1_starts')}))
