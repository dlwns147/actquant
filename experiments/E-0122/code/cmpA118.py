"""E-0118 p1 (3) known-answer A: run118 PK (vllm118 = vllm113 hook + PK kernels, lut sized to M, never binding at this cap) vs PKref (vllm111 PK path
alone), same items / seeds / thresholds / max-seqs: gen_ids must be equal token for token and no eviction round may have fired.
usage: python cmpA118.py <PK rows> <PKref rows> <PK timing>"""
import json, sys
A = {json.loads(l)['id']: json.loads(l) for l in open(sys.argv[1])}; B = {json.loads(l)['id']: json.loads(l) for l in open(sys.argv[2])}
t = [json.loads(l) for l in open(sys.argv[3])][-1]
eq = [i for i in A if i in B and A[i]['gen_ids'] == B[i]['gen_ids']]
fd = {i: next((n for n, (x, y) in enumerate(zip(A[i]['gen_ids'], B[i]['gen_ids'])) if x != y), min(len(A[i]['gen_ids']), len(B[i]['gen_ids']))) for i in A if i in B and i not in eq}
print(json.dumps(dict(items=len(A), ref_items=len(B), equal=len(eq), first_diff=fd, evict_rounds=t['e113']['evict_rounds'], check_fail=t['e113']['check_fail'],
                      slot_mismatch=t['e113']['slot_mismatch'], over_rows=t['e118']['over_rows'], tokens=sum(len(A[i]['gen_ids']) for i in A),
                      max_len=max(A[i]['n_in'] + A[i]['n_gen'] for i in A), T=A[next(iter(A))]['T'], preempted=sum(A[i]['preempted'] for i in A) + sum(B[i]['preempted'] for i in B))))
