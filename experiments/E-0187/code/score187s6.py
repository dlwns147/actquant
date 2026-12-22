"""score187s6.py OUT_DIR RESULT.json: step 6b scorer (step6b.md amended design; written before any output)."""
import json, glob, sys
import numpy as np
from tokenizers import Tokenizer
TE = Tokenizer.from_file('/data-store1/leesangjun/SSD/SJ/actquant_rloop/models/q35_4b_w4awqclipstd_bf16/tokenizer.json').token_to_id('</think>')
R = {}
for f in glob.glob(sys.argv[1] + '/s6_[0-9][0-9].jsonl'):
    for r in map(json.loads, open(f)):
        t = r['t_b']; new = r['gen'][t:]; R[r['group'], r['meta']['arm'], r['meta']['s']] = (min(new.index(TE) if TE in new else 8192, 8192), float(TE in new))
I = sorted({k[0] for k in R}); A = ('EX', 'SW', 'ST', 'HX'); assert len(I) == 80 and len(R) == 960, (len(I), len(R))
M = {a: np.array([[np.mean([R[i, a, s][q] for s in range(3)]) for q in (0, 1)] for i in I]) for a in A}; ix = np.random.default_rng(0).integers(0, 80, (10000, 80))
def ci(d): b = d[ix].mean(1); return [round(float(v), 3) for v in (d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))]
C = dict(TOTAL=('HX', 'EX'), WRITES=('HX', 'ST'), GDN=('ST', 'SW'), KV=('SW', 'EX')); o = dict(arms={a: dict(R=float(M[a][:, 0].mean()), closed=float(M[a][:, 1].mean())) for a in A}, contrasts={c: dict(R=ci(M[x][:, 0] - M[y][:, 0]), closed=ci(M[x][:, 1] - M[y][:, 1])) for c, (x, y) in C.items()})
T = o['contrasts']['TOTAL']['R']; o['verdict'] = 'STATE_MATTERS' if T[1] > 0 else 'NO_MATERIAL_EFFECT' if -290 < T[1] and T[2] < 290 else 'INCONCLUSIVE'
o['named'] = [c for c in ('WRITES', 'GDN', 'KV') if o['contrasts'][c]['R'][1] > 0] if T[1] > 0 else []
B = json.load(open('experiments/E-0187/results/boundary187.json')); o['text_effect'] = ci(M['EX'][:, 0] - np.array([min(B[i]['EE']['rem'], 8192) for i in I]))
json.dump(o, open(sys.argv[2], 'w'), indent=1); print(json.dumps(o, indent=1))
