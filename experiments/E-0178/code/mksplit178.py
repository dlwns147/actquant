"""E-0178 p3 step 0: lock the disjoint nonbenchmark replay split BEFORE any fit or replay result is opened.
Source: E-0155 c24 (cal76, non-benchmark) traces NOT in the E-0165 12-trace split (E-0165 discovery + untouched were both opened by E-0165) -> 12 traces, 4,630-16,384 generated tokens.
Seeded shuffle (seed 178): first 6 = fit ('cal'), last 6 = held-out ('held'). Stream = (chat-template prompt ids + gen_ids) truncated to a multiple of 16 (cap165 needs (T-16) % 16 == 0).
usage: mksplit178.py OUTDIR"""
import json, hashlib, random, sys, os, torch
from transformers import AutoTokenizer
R = '/SSD/actquant_rloop'; OUT = sys.argv[1]; os.makedirs(OUT + '/streams', exist_ok=True)
tr = json.load(open(R + '/E-0155/data/c24_traces.json')); it = {x['id']: x for x in json.load(open(R + '/E-0155/data/c24_items.json'))}
used = {t['id'] for t in json.load(open(R + '/E-0165/split.json'))['traces']}
rest = sorted([t for t in tr if t['id'] not in used], key=lambda t: t['id']); assert len(rest) == 12 and not (used & {t['id'] for t in rest})
tok = AutoTokenizer.from_pretrained(R + '/models/q35_4b_w4awqclipstd_bf16')
rnd = random.Random(178); order = list(range(len(rest))); rnd.shuffle(order); sel = [rest[i] for i in order]; meta = []
for k, t in enumerate(sel):
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': it[t['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(ids) == t['n_in'], (t['id'], len(ids), t['n_in'])
    full = ids + t['gen_ids']; T = len(full) // 16 * 16; full = full[:T]; assert (T - 16) % 16 == 0
    torch.save(dict(ids=full, id=t['id'], n_in=t['n_in']), f'{OUT}/streams/stream{k}.pt')
    meta.append(dict(k=k, id=t['id'], n_in=t['n_in'], T=T, role='cal' if k < 6 else 'held', ids_sha256=hashlib.sha256(json.dumps(full).encode()).hexdigest()))
s = json.dumps(dict(seed=178, source='E-0155/data/c24_traces.json (cal76, non-benchmark) minus the 12 E-0165 traces', traces=meta), sort_keys=True, indent=1)
open(OUT + '/split178.json', 'w').write(s); open(OUT + '/split178.json.sha256', 'w').write(hashlib.sha256(s.encode()).hexdigest() + '\n'); print(s)
