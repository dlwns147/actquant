"""12 paired outputs by a fixed rule, no choice by hand (E-0169; same rule as E-0168/code/pairs12.py): for the pairs (A1,A1c), (B1,B1c) and (A1,B1) on MATH seed 162001: the first two items in id order
where only the first arm is right and the first two where only the second is right (3 pairs x 4 = 12). Prints start/end of each output.
usage: pairs12_169.py <score_dir> [tag pattern, default '{plan}_math_s162001_b*.jsonl']   (rows files hold text/hit_cap; pu_<tag>.jsonl hold the per-unit value)
       pairs12_169.py --selftest"""
import json, glob, sys, os, tempfile
TAG = {'A1': 'DB7', 'A1c': 'HX1017', 'SHAM': 'SHAM'}   # p4: A1 = the DB7 plan (selector tie broken by Eq. 8), A1c = HX1017
PAIRS = (('A1', 'A1c'), ('A1', 'SHAM'), ('A1c', 'SHAM'))   # fixed before any score exists: the control contrast and the two contrasts with the prior promotion sham
def load(d, plan, pat):
    R = {}; C = {}
    for f in sorted(glob.glob(os.path.join(d, pat.format(plan=TAG.get(plan, plan))))):
        if os.path.basename(f).startswith('pu_'): continue
        for l in open(f): r = json.loads(l); R[r.get('id') or r.get('item')] = r
        pu = os.path.join(d, 'pu_' + os.path.basename(f))
        for l in open(pu): r = json.loads(l); C[r.get('id') or r.get('item')] = r
    return R, C
def run(d, pat='{plan}_math_s162001_b*.jsonl', out=sys.stdout):
    D = {p: load(d, p, pat) for p in {x for pr in PAIRS for x in pr}}; n = 0
    for a, b in PAIRS:
        ids = sorted(set(D[a][0]) & set(D[b][0])); val = lambda p, i: float(D[p][1][i].get('value', D[p][1][i].get('correct', 0)))
        for w, l in ((a, b), (b, a)):
            its = [i for i in ids if val(w, i) == 1 and val(l, i) == 0][:2]
            for i in its:
                n += 1; print(f'\n## {i}: {w} right, {l} wrong', file=out)
                for p in (w, l):
                    r = D[p][0][i]; t = r.get('text') or r.get('output') or ''
                    print(f"\n### {p}: capped {r.get('hit_cap', r.get('capped'))}, characters {len(t)}, gold {D[p][1][i].get('gold', r.get('gold'))}\nstart: {t[:300]!r}\nend: {t[-700:]!r}", file=out)
    print(f'\n[{n} paired outputs]', file=out); return n
if __name__ == '__main__':
    if sys.argv[1] == '--selftest':
        import random, io
        d = tempfile.mkdtemp(); rng = random.Random(1)
        for p in ('DB7', 'HX1017', 'SHAM'):
            rows = [dict(id=f'm{i:03d}', text=f'{p} out {i}', hit_cap=0, gold='1') for i in range(40)]; pu = [dict(id=r['id'], value=float((i % 4) in {'DB7': (0, 1), 'HX1017': (1, 2), 'SHAM': (2, 3)}[p])) for i, r in enumerate(rows)]
            open(f'{d}/{p}_math_s162001_b0.jsonl', 'w').write('\n'.join(map(json.dumps, rows))); open(f'{d}/pu_{p}_math_s162001_b0.jsonl', 'w').write('\n'.join(map(json.dumps, pu)))
        buf = io.StringIO(); n = run(d, out=buf); print('selftest paired outputs', n); assert n == 12; print('SELFTEST OK')
    else: run(sys.argv[1], *(sys.argv[2:3]))
