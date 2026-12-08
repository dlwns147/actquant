"""Compare the float16 reference (results/ref_fp16) with the round-0 bf16 reference (results/gate + results/full fp16 files): gate M per map, paired-score agreement."""
import json, glob, collections
def load(fs):
    d = {}
    for f in fs:
        for l in open(f):
            r = json.loads(l); d[(r['bundle'], r['length'], r['label_map'], r['presentation'])] = r
    return d
F = load(glob.glob('results/ref_fp16/*.jsonl')); B = load(glob.glob('results/gate/fp16_*.jsonl') + glob.glob('results/full/fp16_*.jsonl'))
out = {}
for name, D in (('float16', F), ('bfloat16_round0', B)):
    for L in ('long', 'short'):
        for m in (0, 1):
            for rng, lab in ((range(0, 32), 'b0-31'), (range(128), 'b0-127')):
                v = [D[(b, L, m, 'orig')]['paired_score'] for b in rng]; out[f'{name}|{L}|map{m}|{lab}'] = [sum(v) / len(v), len(v), sum(x == 1.0 for x in v)]
agree = collections.Counter(); dc = []
for k, r in F.items():
    if k[3] == 'orig': agree[(k[1], F[k]['paired_score'] == B[k]['paired_score'])] += 1
    dc.append(abs(F[k]['signed_contrast'] - B[k]['signed_contrast']))
out['paired_score_agreement_fp16_vs_bf16'] = {f'{a}|{b}': n for (a, b), n in agree.items()}
dc.sort(); out['abs_contrast_diff_fp16_vs_bf16_median_p95_max'] = [dc[len(dc) // 2], dc[int(.95 * len(dc))], dc[-1]]
json.dump(out, open('results/ref_compare.json', 'w'), indent=1)
for k, v in out.items(): print(k, v)
