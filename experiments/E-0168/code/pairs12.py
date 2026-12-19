"""12 paired outputs by a fixed rule, no choice by hand: for (A1,DB7), (B1,DB7) and (A1,A1sham) on MATH seed 162001: the first two items in id order where only the first plan is right and the first two where only the second is right. Prints start/end of each output."""
import json, glob, sys
S = '/SSD/actquant_rloop/E-0168/score/'; R = {}; C = {}
def key(r): return r.get('id') or r.get('item')
for p in ('A1', 'DB7', 'B1', 'A1sham'):
    R[p] = {}; C[p] = {}
    for b in (0, 1):
        for l in open(f'{S}{p}_math_s162001_b{b}.jsonl'): r = json.loads(l); R[p][key(r)] = r
        for l in open(f'{S}pu_{p}_math_s162001_b{b}.jsonl'): r = json.loads(l); C[p][key(r)] = r
k0 = next(iter(R['A1'])); sys.stderr.write(str({k: str(v)[:60] for k, v in R['A1'][k0].items()}) + '\n' + str({k: str(v)[:60] for k, v in C['A1'][k0].items()}) + '\n')
cor = {}
for l in open('/SSD/actquant_rloop/E-0168/results/rows168.jsonl'):
    r = json.loads(l)
    if r['task'] == 'math' and r['seed'] == 162001: cor[(r['plan'], r['item'])] = r
for a, b in (('A1', 'DB7'), ('B1', 'DB7'), ('A1', 'A1sham')):
    for w, l in ((a, b), (b, a)):
        its = [i for i in sorted(R[a]) if cor[(w, i)]['correct'] == 1 and cor[(l, i)]['correct'] == 0][:2]
        for i in its:
            print(f'\n## {i}: {w} right, {l} wrong')
            for p in (w, l):
                r = R[p][i]; t = r.get('text') or r.get('output') or r.get('response') or ''
                print(f"\n### {p}: capped {cor[(p, i)]['capped']}, characters {len(t)}, gold {C[p][i].get('gold', r.get('gold', r.get('answer')))}\nstart: {t[:300]!r}\nend: {t[-700:]!r}")
