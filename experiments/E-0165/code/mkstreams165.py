"""E-0165 p2: freeze the 12-trace split (6 discovery + 6 untouched) from the 24 non-benchmark cal76 traces of E-0155 (c24_traces.json) with gen_ids length 16384.
Stream = (chat-template prompt ids + gen_ids)[:16384], teacher-forced. Seeded shuffle (seed 165). Writes streams + split.json + sha256 (before any score)."""
import json, hashlib, random, torch, sys
from transformers import AutoTokenizer
R = '/SSD/actquant_rloop'; OUT = R + '/E-0165/streams'
import os; os.makedirs(OUT, exist_ok=True)
tr = json.load(open(R + '/E-0155/data/c24_traces.json')); it = {x['id']: x for x in json.load(open(R + '/E-0155/data/c24_items.json'))}
tok = AutoTokenizer.from_pretrained(R + '/models/q35_4b_w4awqclipstd_bf16')
full = sorted([t for t in tr if len(t['gen_ids']) == 16384], key=lambda t: t['id']); print('full-length traces', len(full))
rnd = random.Random(165); order = list(range(len(full))); rnd.shuffle(order); sel = [full[i] for i in order[:12]]
meta = []
for k, t in enumerate(sel):
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': it[t['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) == t['n_in'], (t['id'], len(ids), t['n_in'])
    full_ids = (ids + t['gen_ids'])[:16384]; assert len(full_ids) == 16384
    torch.save(dict(ids=full_ids, id=t['id'], n_in=t['n_in'], c24_index=[x['id'] for x in tr].index(t['id'])), f'{OUT}/stream{k}.pt')
    meta.append(dict(k=k, id=t['id'], n_in=t['n_in'], role='discovery' if k < 6 else 'untouched', c24_index=[x['id'] for x in tr].index(t['id']), ids_sha256=hashlib.sha256(json.dumps(full_ids).encode()).hexdigest()))
s = json.dumps(dict(seed=165, source='E-0155/data/c24_traces.json (cal76, non-benchmark), gen_ids length 16384', n_full_length=len(full), traces=meta), sort_keys=True, indent=1)
open(R + '/E-0165/split.json', 'w').write(s); h = hashlib.sha256(s.encode()).hexdigest(); open(R + '/E-0165/split.json.sha256', 'w').write(h + '\n'); print(s, h)
