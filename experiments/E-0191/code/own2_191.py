"""own2_191.py: after the verdict of step 3 (EXPLORATORY). Is the rate carried by the run-up of texts that closed? Exact reader and own reader: closing mass (sum of p) per text, unfinished texts only / closed texts at several distances from the end; concentration; texts with a near miss (p > .01) before the last 32"""
import json, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; NM = dict(RSR='HX1017', HG7='HG7', DBR='DB7', W5S='W5S', W5E='W5E'); A = {}
for i in range(3):
    for r in map(json.loads, open(D + f'E-0191/out/rep/own_{i}.jsonl')): A[r['meta']['src'], r['meta']['text']] = np.exp(np.array(r['st'], float)[:, 1]), r['gen'][r['n_end'] - 1] == 248069
O = {}
for a in NM:
    for r in map(json.loads, open(D + f'E-0190/out/d/{a}_0.jsonl')):
        k = a, r['group']
        if k in A: O[k] = np.exp(np.array(r['st'], float)[:len(A[k][0]), 1])
for a in NM:
    K = [k for k in A if k[0] == a]; cl = [k for k in K if A[k][1]]; un = [k for k in K if not A[k][1]]; out = dict(closed=len(cl), n=len(K))
    for h, R in (('exact', {k: A[k][0] for k in K}), ('own', {k: O[k] for k in K})):
        u = np.array([R[k].sum() for k in un]); c = np.array([R[k][:-32].sum() for k in cl]); e = np.array([1 - np.exp(np.log1p(-np.minimum(R[k][-32:], .999999)).sum()) for k in cl])
        out[h] = dict(unfinished_texts_sum_p=round(float(u.mean()), 4), per_1000=round(1e3 * float(u.sum() / sum(len(R[k]) for k in un)), 5), top_text_share=round(float(u.max() / u.sum()), 2), near_miss_unfinished=round(float(np.mean([R[k].max() > .01 for k in un])), 3), closed_before_last32=round(float(c.mean()), 4), closed_last32_prob=round(float(e.mean()), 3), closed_at_place_p=[round(float(v), 3) for v in np.percentile([R[k][-1] for k in cl], (10, 25, 50))])
    print(NM[a], out)
