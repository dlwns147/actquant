"""E-0128 p73 B: accuracy of hybrids vs H7 / HG7 (MATH p12 dev, K3, seeds 6-9, n=120/seed). usage: python3 code/p73/ana_p73acc.py <dir with pu_*.jsonl copies>"""
import json, sys, numpy as np
D = sys.argv[1]
def ld(a):
    r = [json.loads(l) for l in open(f'{D}/{a}.jsonl')]; return {(x['id'], x['k']): float(x['value']) for x in r}
A = {a: ld(a) for a in ('P69H7', 'P69HG7', 'P73HX1017', 'P73HX0', 'P52DB7') if __import__('os').path.exists(f'{D}/{a}.jsonl')}
for a, d in A.items():
    ks = sorted({k for _, k in d}); print(a, 'n=%d' % len(d), 'acc %.1f' % (100*np.mean(list(d.values()))), {k: round(100*np.mean([v for (i, kk), v in d.items() if kk == k]), 1) for k in ks})
def pair(a, b):
    ks = sorted(set(A[a]) & set(A[b])); x = np.array([A[a][k] for k in ks]) - np.array([A[b][k] for k in ks])
    print('paired %s - %s: %+.1f pts  SE %.1f (n=%d)' % (a, b, 100*x.mean(), 100*x.std(ddof=1)/len(x)**.5, len(x)))
for a in ('P73HX1017', 'P73HX0'):
    if a in A: pair(a, 'P69H7'); pair(a, 'P69HG7')
if 'P69HG7' in A: pair('P69HG7', 'P69H7')
