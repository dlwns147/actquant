"""hand-read sampler: p5_hand.py -> prints 20 random capped hit rows (first A|B statement with context) and 20 random capped miss rows (gold, tail, boxed list)."""
import json, glob, random, sys
import p5_det as D
rng = random.Random(1)
recs = []
for f in sorted(glob.glob('out/all_*.jsonl')):
    for l in open(f):
        r = json.loads(l)
        if r['cap']: recs.append(r)
hit = [r for r in recs if r['A'] is not None or r['B'] is not None]; miss = [r for r in recs if r['A'] is None and r['B'] is None]
print(len(recs), len(hit), len(miss))
def text(r):
    d, arm = r['job'].split('/'); idk, seed = r['key'].rsplit('|', 1)
    for l in open(f'/SSD/actquant_rloop/E-0132/{d}/{arm}_pm.jsonl'):
        if f'"seed": {seed},' in l and f'"id": "{idk}"' in l: return json.loads(l)['text']
for tag, S in (('HIT', hit), ('MISS', miss)):
    for n, r in enumerate(rng.sample(S, 20)):
        t = text(r); print(f'\n=== {tag} {n} job={r["job"]} key={r["key"]} gold={r["gold"]!r} L={len(t)} n_gen={r["n_gen"]}')
        if tag == 'HIT':
            ps = [x for x in (r['A'], r['B']) if x is not None]; p = min(ps); print('first hit at char', p, 'A' if r['A'] == p else 'B'); print(repr(t[max(0, p - 120):p + 160]))
        else:
            cs = D.cands(t); print('cands:', [(p, v, k) for p, v, k in cs][:6], 'n', len(cs)); print('TAIL:', repr(t[-350:]))
