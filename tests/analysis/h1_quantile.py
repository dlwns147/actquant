# 12-02 H1 token-level test: does the benchmark-relevant signal sit at CONFIDENT tokens (where J's Var_p weighting discounts errors)?
# Per config: mean squared signed top-2 margin error dm^2 within teacher-margin quartiles (Q1 low margin .. Q4 high margin) of J's 16 x 512
# tail; also the JSD-like weighted version w = p_top (1 - p_top) proxy from the teacher margin (e / (1+e)^2 with e = exp(-m)) to mimic J.
import json, glob, numpy as np
TM = np.array(json.load(open('save/spec/Qwen3-8B_S_p0.jsonl.teacher_margins.json'))['m_all']); qs = np.quantile(TM, [0.25, 0.5, 0.75])
Q = np.digitize(TM, qs); W = np.exp(-TM) / (1 + np.exp(-TM)) ** 2
out = open('save/spec/Qwen3-8B_H1q.jsonl', 'w')
for f in sorted(glob.glob('save/spec/Qwen3-8B_S_p[01].jsonl')):
    for x in map(json.loads, open(f)):
        dm = np.array(x['per_doc']['dm_all']); r = {f'q{k + 1}': float(np.mean(dm[Q == k] ** 2)) for k in range(4)}
        r['wdm2'] = float(np.mean(W * dm ** 2)); r['dm2'] = float(np.mean(dm ** 2))
        out.write(json.dumps(dict(tag=x['tag'], J=x['J'], **r)) + '\n')
print('quartile edges', qs)
