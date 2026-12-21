"""E-0184 D1 panel: HX1017 histories under quad (E-0183 score rows, seed 162001): 24 capped (12 MATH-200 + 12 Zebra-546; fewer of one task -> filled from
the other) + 16 finished (8 + 8, n_gen >= 1,536 so that p1 = 1,024 lies inside), random.Random(184) draws. Fields as panel184 (hid, stratum QC/QN, task,
prompt_ids (length asserted = stored n_in), hist, points [1, 1024], seed_orig = stored seed + idx). usage (container): mkd1_184.py OUT.json"""
import json, random, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); S = '/SSD/actquant_rloop/E-0183/score/'
items = {'math': {x['id']: x for x in json.load(open('/SSD/actquant_rloop/E-0180/poc/math200.json'))},
         'zebra': {x['id']: x for x in json.load(open('/SSD/actquant_rloop/E-0169/p3/items_final/ZEBRA_MANIFEST169.json'))}}
G = {t: [json.loads(l) for l in open(S + f'HX1017_{t}{n}.jsonl')] for t, n in (('math', 200), ('zebra', 546))}
rng = random.Random(184); out = []; cnt = {}
for t in ('math', 'zebra'):
    cap = sorted((r for r in G[t] if r['hit_cap']), key=lambda r: r['id']); fin = sorted((r for r in G[t] if not r['hit_cap'] and r['n_gen'] >= 1536), key=lambda r: r['id'])
    cnt[t] = dict(rows=len(G[t]), capped=len(cap), finished_ge1536=len(fin)); G[t] = (cap, fin)
nc = {t: min(12, len(G[t][0])) for t in G}; short = 24 - sum(nc.values())
for t in G:
    extra = min(short, len(G[t][0]) - nc[t]); nc[t] += extra; short -= extra
for st, j, n in (('QC', 0, nc), ('QN', 1, {'math': 8, 'zebra': 8})):
    for t in ('math', 'zebra'):
        for r in rng.sample(G[t][j], n[t]):
            x = items[t][r['id']]
            pid = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
            assert len(pid) == r['n_in'], (r['id'], len(pid), r['n_in'])
            out.append(dict(hid=f'd{len(out):02d}', stratum=st, task=t, id=r['id'], idx=r['idx'], prompt_ids=pid, hist=r['gen_ids'], n_gen=r['n_gen'], hit_cap=r['hit_cap'],
                            points=[1, 1024], seed_orig=int(r['seed']) + int(r['idx']), gold=r.get('gold'), fullcap=True))
json.dump(out, open(sys.argv[1], 'w')); print(cnt, {st: sum(o['stratum'] == st for o in out) for st in ('QC', 'QN')}, {t: sum(o['task'] == t for o in out) for t in ('math', 'zebra')})
