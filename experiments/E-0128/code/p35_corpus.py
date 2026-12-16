"""E-0128 p35 step 1b (gs15 aqrl_main, cwd E-0128, vllm venv python): build the two calibration corpora, 32 x 2048 tokens each.
MATH: first 32 candidates (items_cal order) whose bf16 W16 generation finished with stop (not cap) and prompt+answer >= 2048 tokens; ids = (chat-template prompt + generated ids)[:2048].
WIKI: the E-0118 calib draw (WikiText-2 train, seed 0, 32 starts x 2048). For the JSD harness (needs a chat prompt) each wiki row is an item with EMPTY user text: prompt = template of '', gen_ids = the first 2048-n_in raw wiki tokens (so scored tokens = 2048 - n_in, total tokens 2048).
Writes p35/calib_{math,wiki}_ids.pt [32,2048], p35/traces_{math,wiki}.json (id,n_in,n_gen,finish,gen_ids), p35/items_{math,wiki}.json, p35/corpus_stats.json."""
import json, torch
from transformers import AutoTokenizer
M = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'; tok = AutoTokenizer.from_pretrained(M); L = 2048
tmpl = lambda u: tok(tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
items = json.load(open('p35/items_cal.json')); rows = {}
for l in open('p35/gen/A0_w16_pm.jsonl'):
    r = json.loads(l); rows[r['id']] = r
st = dict(n_cand=len(items), n_rows=len(rows)); mt, mi, mids = [], [], []; short = []; capped = []
for x in items:
    r = rows.get(x['id'])
    if r is None: continue
    if r['finish'] != 'stop' or r['hit_cap']: capped.append(x['id']); continue
    p = tmpl(x['user']); assert len(p) == r['n_in'], (x['id'], len(p), r['n_in'])
    if len(p) + len(r['gen_ids']) < L: short.append(x['id']); continue
    if len(mt) == 32: break
    full = (p + r['gen_ids'])[:L]; mids.append(full)
    mt.append(dict(id=x['id'], n_in=len(p), n_gen=L - len(p), finish='stop', gen_ids=full[len(p):])); mi.append(x)
assert len(mt) == 32, ('only', len(mt), 'usable of', len(items))
st.update(math_cap_hit=capped, math_too_short=short, math_n_in=[t['n_in'] for t in mt], math_full_gen_len=[len(rows[t['id']]['gen_ids']) for t in mt])
torch.save(torch.tensor(mids), 'p35/calib_math_ids.pt'); json.dump(mt, open('p35/traces_math.json', 'w')); json.dump(mi, open('p35/items_math.json', 'w'))
from datasets import load_dataset
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]; g = torch.Generator().manual_seed(0)
starts = torch.randint(0, len(ids) - L, (32,), generator=g); W = torch.stack([ids[s:s + L] for s in starts.tolist()])
torch.save(W, 'p35/calib_wiki_ids.pt'); n0 = len(tmpl('')); wt, wi = [], []
for k in range(32):
    wt.append(dict(id=f'wiki|{k}', n_in=n0, n_gen=L - n0, finish='stop', gen_ids=W[k, :L - n0].tolist())); wi.append(dict(id=f'wiki|{k}', user='', idx=k, gold='', level='', subject='wiki', bench='wiki'))
json.dump(wt, open('p35/traces_wiki.json', 'w')); json.dump(wi, open('p35/items_wiki.json', 'w')); st.update(wiki_n_in=n0, wiki_starts=starts.tolist())
json.dump(st, open('p35/corpus_stats.json', 'w')); print(json.dumps({k: v for k, v in st.items() if k not in ('wiki_starts',)})[:1500])
