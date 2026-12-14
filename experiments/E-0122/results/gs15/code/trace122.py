"""E-0122 p1: choose 120 A0 traces (8-16K generated tokens, finish == stop, not capped) from the screening rows of gen122: 60 in 8,192-12,287 and
60 in 12,288-16,383, the first 60 of each by sha256(id) (rule fixed before reading lengths).  -> traces122.json (+ items_sel.json for jsd122).
  python trace122.py <screen dir> <pool122.json> <out traces.json> <out items_sel.json>"""
import glob, hashlib, json, sys
sd, pool, out, outi = sys.argv[1:5]; P = {x['id']: x for x in json.load(open(pool))}; rows = {}
for fn in sorted(glob.glob(sd + '/A0_*_pm.jsonl')):
    for l in open(fn):
        r = json.loads(l)
        if r['id'] in P and r.get('k', 0) == 0:
            assert r['id'] not in rows; rows[r['id']] = dict(file=fn.split('/')[-1], **{k: r[k] for k in ('id', 'idx', 'seed', 'n_in', 'n_gen', 'finish', 'hit_cap', 'gen_ids')})
ok = [r for r in rows.values() if r['finish'] == 'stop' and not r['hit_cap'] and r['n_gen'] == len(r['gen_ids']) and 8192 <= r['n_gen'] < 16384]
h = lambda r: hashlib.sha256(r['id'].encode()).hexdigest()
lo = sorted([r for r in ok if r['n_gen'] < 12288], key=h); hi = sorted([r for r in ok if r['n_gen'] >= 12288], key=h)
print(json.dumps(dict(rows=len(rows), finished=sum(r['finish'] == 'stop' for r in rows.values()), capped=sum(r['hit_cap'] for r in rows.values()), eligible=len(ok), bin_8_12=len(lo), bin_12_16=len(hi))))
sel = lo[:60] + hi[:60]; assert len(lo) >= 60 and len(hi) >= 60, 'not enough traces'
sel.sort(key=lambda r: r['id'])
json.dump([dict(r, bin='8-12K' if r['n_gen'] < 12288 else '12-16K') for r in sel], open(out, 'w'))
json.dump([P[r['id']] for r in sel], open(outi, 'w'))
print('traces', len(sel), 'tokens', sum(len(r['gen_ids']) for r in sel), 'last token ids', sorted({r['gen_ids'][-1] for r in sel}))
