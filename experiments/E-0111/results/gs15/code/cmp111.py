"""E-0111 exec_1: compare unit-test rows (test111.sh): token-identical pairs and the mid-schedule runs' first divergence."""
import glob, json, os, sys
d = sys.argv[1]
def rows(n):
    f = glob.glob(f'{d}/{n}/*_short200.jsonl') + glob.glob(f'{d}/{n}/*_e90.jsonl')
    return {(json.loads(l)['id'], json.loads(l)['k']): json.loads(l)['gen_ids'] for fn in f for l in open(fn)}
def div(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return i
    return None if len(a) == len(b) else min(len(a), len(b))
ok = True
for x, y, must in (('LS0', 'K3S5', 1), ('LSinf', 'K', 1), ('PK0', 'K2', 1), ('LSP0', 'K2S5', 1), ('LSmid', 'K', 0), ('LSmid', 'K3S5', 0), ('PKmid', 'K2', 0), ('LSPmid', 'PKmid', 0)):
    A, B = rows(x), rows(y)
    if not A or not B: print(f'{x} vs {y}: missing rows ({len(A)} / {len(B)})'); ok = ok and not must; continue
    ds = {k: div(A[k], B[k]) for k in A if k in B}
    same = all(v is None for v in ds.values())
    print(f'{x} vs {y}: n {len(ds)} identical {same} first divergence {sorted(ds.values(), key=lambda v: -1 if v is None else v)} {"(must be identical)" if must else ""}')
    if must and not same: ok = False
print('[cmp111]', 'PASS' if ok else 'FAIL')
