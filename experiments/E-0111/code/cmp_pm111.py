"""E-0111 exec_2 e2e check of the per-layer PM thresholds: LSP_pmchk (layers 0-3 never leave 4 b; 4-7 go to 2 b after 9,728) vs LSP_unichk (exec_1 uniform:
all layers 4 b to 14,208). Same items, seeds, batch, harness: the KV values are identical until total length 9,728, so the token streams must agree at least
up to 9,728 - n_in generated tokens (PASS); first divergence reported (a later divergence shows the per-layer thresholds act).  python cmp_pm111.py <dir>"""
import json, sys
d = sys.argv[1]; A = {json.loads(l)['id']: json.loads(l) for l in open(f'{d}/LSP_pmchk_pm.jsonl')}; B = {json.loads(l)['id']: json.loads(l) for l in open(f'{d}/LSP_unichk_pm.jsonl')}
out = []
for i in sorted(A):
    a, b = A[i]['gen_ids'], B[i]['gen_ids']; n = min(len(a), len(b)); fd = next((t for t in range(n) if a[t] != b[t]), None)
    if fd is None and len(a) != len(b): fd = n
    first_total = None if fd is None else A[i]['n_in'] + fd + 1
    out.append(dict(id=i, n_in=A[i]['n_in'], len_pm=len(a), len_uni=len(b), first_diff_gen=fd, first_diff_total=first_total, ok=first_total is None or first_total > 9728))
print(json.dumps(dict(rows=out, PASS=all(r['ok'] for r in out) and len(out) == 2)))
