"""Readability gate: M = mean paired_score over bundles (pairs of orig/swapped), per arm, length, label map; gate on FP16 long M (both maps pooled) in [0.55, 0.97]."""
import json, glob, os, collections, statistics as st
out = {}
for f in sorted(glob.glob('results/gate/*.jsonl')):
    rs = [json.loads(l) for l in open(f)]
    arm = os.path.basename(f).replace('_b0-32.jsonl', '')
    d = collections.defaultdict(list); t = collections.defaultdict(list); unp = collections.defaultdict(list); ties = collections.Counter()
    for r in rs:
        t[r['length']].append(r['elapsed_seconds'])
        if r['presentation'] == 'orig':
            d[(r['length'], r['label_map'])].append(r['paired_score'])
            if r['paired_score'] == 0.5: ties[(r['length'], r['label_map'])] += 1
        unp[(r['length'], r['label_map'], r['presentation'])].append(1.0 if (r['signed_contrast'] > 0) == (r['presentation'] == 'orig') else 0.0)
    o = {'n_records': len(rs), 'n_bundles': len({r['bundle'] for r in rs}), 'model_dtype': rs[0]['model_dtype'],
         'memory_bytes': rs[0]['memory_bytes'], 'cap_bytes': rs[0]['cap_bytes'], 'peak_memory_bytes_max': max(r['peak_memory_bytes'] for r in rs),
         'context_tokens_long_minmax': [min(r['context_tokens'] for r in rs if r['length'] == 'long'), max(r['context_tokens'] for r in rs if r['length'] == 'long')]}
    for L in ('short', 'long'):
        o[f'M_{L}'] = st.mean(d[(L, 0)] + d[(L, 1)])
        for m in (0, 1): o[f'M_{L}_map{m}'] = st.mean(d[(L, m)]); o[f'ties_{L}_map{m}'] = ties[(L, m)]
        for m in (0, 1):
            for p in ('orig', 'swapped'): o[f'unpaired_acc_{L}_map{m}_{p}'] = st.mean(unp[(L, m, p)])
        o[f'sec_per_forward_{L}_mean'] = st.mean(t[L])
    out[arm] = o
m = out['fp16_fp16']['M_long']
out['gate'] = {'fp16_long_M': m, 'window': [0.55, 0.97], 'pass': 0.55 <= m <= 0.97}
json.dump(out, open('results/gate_summary.json', 'w'), indent=1)
for k, v in out.items(): print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
