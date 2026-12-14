"""E-0125 p1: gen_ids first-divergence between two generation row files (same items, same seeds k): per (id, k) the first token index where
gen_ids differ (identical rows: none). json only (runs on the gs15 host).  python3 div125.py <out.json> <name>=<new.jsonl>:<ref.jsonl> ..."""
import json, sys
def rows(fn): return {(r['id'], r.get('k', 0)): r['gen_ids'] for r in map(json.loads, open(fn))}
out = {}
for spec in sys.argv[2:]:
    name, files = spec.split('=', 1); fa, fb = files.split(':'); A, B = rows(fa), rows(fb)
    keys = sorted(set(A) & set(B)); fd = []; same = 0
    for k in keys:
        a, b = A[k], B[k]; d = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if d is None and len(a) == len(b): same += 1; continue
        fd.append(d if d is not None else min(len(a), len(b)))
    fd.sort(); q = lambda p: fd[min(len(fd) - 1, int(p * len(fd)))] if fd else None
    out[name] = dict(new=fa, ref=fb, n=len(keys), identical=same, diverged=len(fd), first_div_min=fd[0] if fd else None, first_div_q25=q(0.25), first_div_median=q(0.5),
                     first_div_q75=q(0.75), first_div_max=fd[-1] if fd else None, first_div_lt256=sum(x < 256 for x in fd), first_div_lt1024=sum(x < 1024 for x in fd), first_div=fd)
    print(name, {k: v for k, v in out[name].items() if k != 'first_div'}, flush=True)
json.dump(out, open(sys.argv[1], 'w'))
