"""E-0105 step 1: eligible items = E-0100 raw98g items where R is correct and S5 is capped.
R correctness: E-0100 results/outputs.jsonl (finalize100 over raw98g, E-0087 finalize87.score, capped = 0); S5 capped: the raw98g S5 row's
hit_cap (finalize100 scores a capped row 0, so no grading is needed for S5). Raw rows are located as finalize100 does: <raw>/<arm>_<part>.jsonl.
Writes results/eligible.json (id, idx, part, level, fp bin, fp length, R / S5 lengths) and results/s5_prefix.json (first 8,192 S5 gen_ids, for X_t).
usage: python eligible105.py [--raw DIR] (host paths by default; container paths with --raw /SSD/actquant_rloop/E-0100/raw98g)"""
import argparse, json, os
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E = os.path.dirname(X)
ap = argparse.ArgumentParser(); ap.add_argument('--raw', default='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0100/raw98g'); a = ap.parse_args()
R = {}
for l in open(f'{E}/E-0100/results/outputs.jsonl'):
    z = json.loads(l)
    if z['group'] == 'R': assert z['raw'].endswith(f"raw98g/R_{z['part']}.jsonl"); R[z['id']] = z
assert len(R) == 400
S5 = {}
for p in ('e90', 'new200'):
    for l in open(f'{a.raw}/S5_{p}.jsonl'):
        x = json.loads(l); assert x['id'] not in S5 and x['engine'] == 'p98g-packed-S5' and x['cap'] == 32768
        S5[x['id']] = dict(part=p, idx=x['idx'], hit_cap=bool(x['hit_cap']), n=x['n_tokens'], pre=x['gen_ids'][:8192], prompt_len=x['prompt_len'])
assert len(S5) == 400 and set(S5) == set(R)
el = []
for i in sorted(R):
    r, s = R[i], S5[i]
    if r['acc'] == 1 and s['hit_cap']:
        assert s['n'] == 32768 and r['cap_hit'] == 0
        el.append(dict(id=i, idx=s['idx'], part=r['part'], level=r['level'], fp_bin=r['fp_bin'], fp_total=r['fp_total'], prompt_len=r['prompt_len'], R_tokens=r['n_tokens'], S5_tokens=s['n']))
tab = lambda k: {v: sum(e[k] == v for e in el) for v in sorted({e[k] for e in el})}
n_cap = sum(s['hit_cap'] for s in S5.values()); n_rc = sum(r['acc'] for r in R.values())
rec = dict(source=dict(R=f'{E}/E-0100/results/outputs.jsonl (group R, raw98g)', S5=f'{a.raw}/S5_{{e90,new200}}.jsonl'), n_items=400, R_correct=n_rc, S5_capped=n_cap,
           n_eligible=len(el), by_fp_bin=tab('fp_bin'), by_level=tab('level'), by_part=tab('part'), items=el)
os.makedirs(f'{X}/results', exist_ok=True)
json.dump(rec, open(f'{X}/results/eligible.json', 'w'), indent=1)
json.dump({e['id']: S5[e['id']]['pre'] for e in el}, open(f'{X}/results/s5_prefix.json', 'w'))
print(len(el), rec['by_fp_bin'], rec['by_level'], 'R correct', n_rc, 'S5 capped', n_cap)
