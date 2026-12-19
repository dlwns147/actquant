"""E-0168 p3: streams for the 12 c24 traces that E-0165 did not capture (3 full-length + 9 shorter), same construction as mkstreams165.py:
stream = (chat-template prompt ids + gen_ids)[:16384], then cut to a multiple of 128 (real 128-token K3 cache path). Writes split168.json + sha256."""
import json, hashlib, torch, os
R = '/SSD/actquant_rloop'; OUT = R + '/E-0168/p3/streams'; os.makedirs(OUT, exist_ok=True)
from transformers import AutoTokenizer
tr = json.load(open(R + '/E-0155/data/c24_traces.json')); it = {x['id']: x for x in json.load(open(R + '/E-0155/data/c24_items.json'))}
done = {m['id'] for m in json.load(open(R + '/E-0165/split.json'))['traces']}
tok = AutoTokenizer.from_pretrained(R + '/models/q35_4b_w4awqclipstd_bf16'); meta = []
rest = sorted([t for t in tr if t['id'] not in done], key=lambda t: (len(t['gen_ids']), t['id']))
for k, t in enumerate(rest):
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': it[t['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) == t['n_in']
    full = (ids + t['gen_ids'])[:16384]; L = len(full) // 128 * 128; full = full[:L]
    torch.save(dict(ids=full, id=t['id'], n_in=t['n_in']), f'{OUT}/stream{k}.pt')
    meta.append(dict(k=k, id=t['id'], n_in=t['n_in'], T=L, c24_index=[x['id'] for x in tr].index(t['id']), ids_sha256=hashlib.sha256(json.dumps(full).encode()).hexdigest()))
s = json.dumps(dict(source='c24_traces.json minus E-0165 split', traces=meta), sort_keys=True, indent=1); open(R + '/E-0168/p3/split168.json', 'w').write(s)
print(len(meta), [m['T'] for m in meta], hashlib.sha256(s.encode()).hexdigest())
