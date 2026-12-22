"""acc190s1.py OUT.json: EXPLORATORY (not in the frozen rule): are the answers of stage 1 right? Exact ZebraLogic grid after </think> (tasks99.zebra_score, as score169); not finished = wrong.
Paired by item (3 seeds averaged), bootstrap over 80 items. Also: of the rows HX leaves open or gets wrong, how many the arm gets right, and the reverse; accuracy among finished rows."""
import json, glob, sys, os
import numpy as np
for p in ('/SSD/actquant_rloop/E-0128/code125', *glob.glob('/SSD/actquant_rloop/E-*/**/tasks99.py', recursive=False), '/SSD/actquant_rloop/E-0098/code98', '/SSD/actquant_rloop/E-0099/code99'): sys.path.append(p)
if len(sys.argv) > 2: sys.path.insert(0, sys.argv[2])
import tasks99
from tokenizers import Tokenizer
T = Tokenizer.from_file('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16/tokenizer.json'); TE = T.token_to_id('</think>'); S = {}
for f in sorted(glob.glob('/SSD/actquant_rloop/E-0187/out/s6/s6_[0-9][0-9].jsonl') + glob.glob('/SSD/actquant_rloop/E-0190/out/s1/s1_[0-9][0-9].jsonl') + glob.glob('/SSD/actquant_rloop/E-0190/out/s1/s1_b[0-9][0-9].jsonl')):
    for r in map(json.loads, open(f)):
        k = (r['group'], r['meta']['arm'], r['meta']['s'])
        if k in S: continue
        g = r['gen'][r['t_b']:]; c = TE in g; e = bool(r['stopped']); txt = T.decode(g[g.index(TE) + 1:], skip_special_tokens=False) if c else ''
        S[k] = (float(tasks99.zebra_score(txt, r['meta']['gold'])['value']) if c and e else 0.0, float(c and e))
I = sorted({k[0] for k in S}); A = [a for a in ('EX', 'SW', 'ST', 'HX', 'RSR', 'FLIP', 'BDR') if (I[0], a, 0) in S]; Z = {a: np.array([[S[i, a, s] for s in range(3)] for i in I]) for a in A}; ix = np.random.default_rng(0).integers(0, len(I), (10000, len(I)))
def ci(d): b = d[ix].mean(1) * 100; return [round(float(v), 1) for v in (d.mean() * 100, *np.percentile(b, (2.5, 97.5)))]
o = dict(n=len(I), arms={a: dict(acc=round(100 * Z[a][..., 0].mean(), 1), finished=round(100 * Z[a][..., 1].mean(), 1), acc_of_finished=round(100 * Z[a][..., 0].sum() / Z[a][..., 1].sum(), 1), finished_wrong=int((Z[a][..., 1] - Z[a][..., 0]).sum())) for a in A})
o['acc_diff'] = {f'{a} - {b}': ci((Z[a] - Z[b])[..., 0].mean(1)) for a, b in (('RSR', 'HX'), ('RSR', 'FLIP'), ('RSR', 'ST'), ('RSR', 'EX'), ('FLIP', 'HX'), ('ST', 'HX'), ('BDR', 'HX'), ('RSR', 'BDR')) if a in A and b in A}
h = Z['HX'][..., 0]; o['rows_vs_HX'] = {a: dict(gained=int(((Z[a][..., 0] == 1) & (h == 0)).sum()), lost=int(((Z[a][..., 0] == 0) & (h == 1)).sum())) for a in A if a != 'HX'}
json.dump(o, open(sys.argv[1], 'w'), indent=1); print(json.dumps(o))
