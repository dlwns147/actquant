import json, numpy as np
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); D = '/SSD/actquant_rloop/'
R = [json.loads(l) for l in open(D + 'E-0191/out/f/fHT_0.jsonl')]; Q = {json.loads(l)['group']: json.loads(l) for l in open(D + 'E-0190/out/d/RSR_0.jsonl')}
print('closed', sum(248069 in r['gen'] for r in R), 'of', len(R))
for w in range(0, 16384, 2048):
    f = lambda S, c: round(float(np.mean([np.mean([s[c] for s in r['st'][w:w + 2048]]) for r in S if len(r['st']) > w + 512])), 3); u = lambda S: round(float(np.mean([len(set(r['gen'][w:w + 512])) for r in S if len(r['gen']) > w + 512])), 1); print(w, 'entropy HT', f(R, 3), 'HX', f(Q.values(), 3), 'unique in 512: HT', u(R), 'HX', u(Q.values()))
for r in R[:4]: print('-----', r['rid'], len(r['gen'])); [print(f'@{p}:', repr(T.decode(r['gen'][p:p + 70]))) for p in (300, 1500, 4000, 12000)]
