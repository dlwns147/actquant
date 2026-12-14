"""E-0118 p1 (1): A0 length strata (rule fixed before reading the rows). Rows: run of gen118 --arm A0 (bf16 KV + fp32 state), seed 118000 + idx, k 0,
cap 16,384, on prep118 screen chunks (E-0120 pool120 MATH train minus E-0120 screen / dev; locked sha256 order).
A0 length = n_gen of a row that STOPPED (eos / im_end); capped rows (no stop by 16,384) and n_gen < 2,048 are outside every bin.
Bins: 2-4K [2048, 4096), 4-8K [4096, 8192), 8-12K [8192, 12288), 12-16K [12288, 16384). Target >= 300 per bin.
Pilot = the first 30 items of each bin in the locked order (idx ascending) -> items/pilot118.json (120 items).
usage: python strata118.py <items dir> <rows.jsonl>[,...] <screen json>[,...]"""
import collections, json, sys
D, rows, scr = sys.argv[1], sys.argv[2].split(','), sys.argv[3].split(',')
IT = {x['id']: x for f in scr for x in json.load(open(f))}
B = [(2048, 4096, '2-4K'), (4096, 8192, '4-8K'), (8192, 12288, '8-12K'), (12288, 16384, '12-16K')]
R = {}
for f in rows:
    for l in open(f):
        r = json.loads(l); R[r['id']] = r
out = []; cnt = collections.Counter()
for i, r in R.items():
    if r['hit_cap']: cnt['capped'] += 1; continue
    b = next((n for lo, hi, n in B if lo <= r['n_gen'] < hi), None)
    if b is None: cnt['<2K'] += 1; continue
    x = IT[i]; cnt[b] += 1
    out.append(dict(id=i, idx=x['idx'], bin=b, a0_len=r['n_gen'], prompt_len=r['n_in'], level=x['level'], subject=x['subject'], gold=x['gold'], user=x['user'],
                    source='MATH train (E-0120 pool120 order)'))
out.sort(key=lambda x: x['idx'])
pilot = []
for _, _, n in B: pilot += [x for x in out if x['bin'] == n][:30]
lv = collections.Counter((x['bin'], x['level']) for x in out)
info = dict(rule=__doc__.split('usage:')[0], screened=len(R), screen_items=len(IT), missing=len(set(IT) - set(R)), counts=dict(cnt),
            by_level={b: {l: lv[(b, l)] for l in sorted({x['level'] for x in out})} for _, _, b in B},
            prompt_len={b: [min(x['prompt_len'] for x in out if x['bin'] == b), max(x['prompt_len'] for x in out if x['bin'] == b)] for _, _, b in B if cnt[b]},
            pilot=len(pilot), pilot_ids=[x['id'] for x in pilot])
json.dump(dict(info=info, items=out), open(f'{D}/strata118.json', 'w'))
json.dump([{k: x[k] for k in ('id', 'idx', 'user', 'gold', 'level', 'subject', 'bin', 'a0_len')} | dict(bench='math') for x in pilot], open(f'{D}/pilot118.json', 'w'))
print(json.dumps({k: v for k, v in info.items() if k not in ('rule', 'pilot_ids')}))
