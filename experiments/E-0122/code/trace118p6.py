"""E-0118 p6: pull the A0 traces (bf16 KV + fp32 state, k 0, screening rows) of the 120 pilot items -> p6/traces118p6.json.
Checks: every pilot id found exactly once, finish == stop, n_gen == a0_len (strata118 length), len(gen_ids) == n_gen <= 16,384.
  python3 trace118p6.py <pilot118.json> <screen dir> <out.json>"""
import glob, json, sys
items = json.load(open(sys.argv[1])); want = {x['id']: x for x in items}; got = {}
for fn in sorted(glob.glob(sys.argv[2] + '/A0_*_pm.jsonl')):
    for l in open(fn):
        if not any(i in l[:400] for i in ('"mathtrain|',)): continue
        r = json.loads(l)
        if r['id'] in want and r.get('k', 0) == 0:
            assert r['id'] not in got, ('dup', r['id']); got[r['id']] = dict(file=fn.split('/')[-1], **{k: r[k] for k in ('id', 'idx', 'seed', 'n_in', 'n_gen', 'finish', 'hit_cap', 'gen_ids')})
miss = [i for i in want if i not in got]; assert not miss, miss
out = []
for x in items:
    g = got[x['id']]; assert g['finish'] == 'stop' and not g['hit_cap'] and g['n_gen'] == x['a0_len'] == len(g['gen_ids']) <= 16384, (x['id'], g['n_gen'], x['a0_len'])
    out.append(dict(g, bin=x['bin'], a0_len=x['a0_len']))
json.dump(out, open(sys.argv[3], 'w'))
print('traces', len(out), 'tokens', sum(len(o['gen_ids']) for o in out), 'last token ids', sorted({o['gen_ids'][-1] for o in out}))
