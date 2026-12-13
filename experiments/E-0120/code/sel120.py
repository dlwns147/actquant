"""E-0120 eligibility count + dev items (rule fixed before any HF measurement).
Rows: gen120 (run111b copy) PK arm rows on items/screen120.json (locked sha256 order), seed 120000 + idx, k 0, cap 10,241 (= 8,192 + 2,048 + 1).
Eligible ("PK run still reasoning at 8,192") = n_gen > 8192 (no stop token among the first 8,192 generated tokens).
Dev items = the first NDEV (8) eligible items in the locked order whose trace also covers the forced carry (n_gen >= 8192 + 2048 + 1, i.e. capped at
10,241 here); eligible-but-shorter items before them are counted (skipped_short). fp32 items = the first NFP (4) dev items.
usage: python sel120.py '<rows glob>' <items json> <out json> [NDEV=8] [NFP=4] [WIN0=7168] [CARRY=2048]"""
import collections, glob, json, sys
from transformers import AutoTokenizer
rg, itf, out = sys.argv[1:4]; ND = int(sys.argv[4]) if len(sys.argv) > 4 else 8; NF = int(sys.argv[5]) if len(sys.argv) > 5 else 4
W0 = int(sys.argv[6]) if len(sys.argv) > 6 else 7168; CA = int(sys.argv[7]) if len(sys.argv) > 7 else 2048
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
order = json.load(open(itf)); pos = {x['id']: n for n, x in enumerate(order)}; items = {x['id']: x for x in order}
rows = {}
for fn in sorted(glob.glob(rg)):
    for l in open(fn):
        r = json.loads(l)
        if r['id'] in pos: rows.setdefault(r['id'], r)
L = sorted(rows.values(), key=lambda r: pos[r['id']])
el = [r for r in L if r['n_gen'] > 8192]
cnt = lambda X, f: dict(sorted(collections.Counter(f(x) for x in X).items()))
dev, short = [], 0
for r in el:
    if len(dev) == ND: break
    if r['n_gen'] < 8192 + CA + 1: short += 1; continue
    x = items[r['id']]
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True),
              add_special_tokens=False).input_ids
    assert len(ids) == r['prompt_len'] == r['n_in'], (len(ids), r['prompt_len'])
    dev.append(dict(key=f"{r['id']}#k{r['k']}", id=r['id'], idx=r['idx'], level=r['level'], gold=x['gold'], P=len(ids), n_gen=r['n_gen'], hit_cap=r['hit_cap'],
                    fp32=len(dev) < NF, prompt_ids=ids, gen_ids=r['gen_ids'][:8192 + CA + 1]))
info = dict(rule=__doc__.split('usage:')[0], screened=len(order), rows=len(L), missing=len(order) - len(L), eligible=len(el),
            eligible_rate=len(el) / max(len(L), 1), eligible_by_level=cnt(el, lambda r: r['level']), rows_by_level=cnt(L, lambda r: r['level']),
            stopped_le8192=sum(r['n_gen'] <= 8192 for r in L), capped=sum(r['hit_cap'] for r in L), skipped_short=short, dev=[d['key'] for d in dev])
json.dump(dict(info=info, dev=dev), open(out, 'w'))
print(json.dumps({k: v for k, v in info.items() if k != 'rule'}))
