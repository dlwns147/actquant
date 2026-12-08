# 12-02 H3 (margin erosion) 2x2 from the spec_probe outputs (P1 / R10b review design): positions {confident (teacher margin > median), all}
# x drift {zero, fitted}; plus the direct estimator = observed crossing rate (m + dm < 0, a lower bound on top-1 change). Gaussian moments of dm
# are fitted per config on the OTHER documents (leave-one-document-out) to avoid in-sample fitting. Writes save/spec/Qwen3-8B_H3.jsonl.
import json, glob, numpy as np
from math import erf, sqrt
Phi = np.vectorize(lambda z: 0.5 * (1 + erf(z / sqrt(2))))
TMs = json.load(open(glob.glob('save/spec/Qwen3-8B_S_p0.jsonl.teacher_margins.json')[0]))['m_all']   # docs x T
TM = np.array(TMs); med = np.median(TM); CONF = TM > med
out = open('save/spec/Qwen3-8B_H3.jsonl', 'w')
for f in sorted(glob.glob('save/spec/Qwen3-8B_S_p*.jsonl')):
    for x in map(json.loads, open(f)):
        dm = np.array(x['per_doc']['dm_all']); nd = dm.shape[0]; r = {}
        for pos, mask in (('conf', CONF), ('all', np.ones_like(CONF, bool))):
            cross = float(np.mean((TM + dm)[mask] < 0)); rz, rf = [], []
            for d in range(nd):
                o = np.concatenate([dm[e][mask[e]] for e in range(nd) if e != d]); mu, sd = o.mean(), o.std() + 1e-9
                m_ = TM[d][mask[d]]; rz.append(Phi(-m_ / sd).mean()); rf.append(Phi(-(m_ + mu) / sd).mean())
            r[f'cross_{pos}'] = cross; r[f'risk0_{pos}'] = float(np.mean(rz)); r[f'riskmu_{pos}'] = float(np.mean(rf))
        r['mu_conf'] = float(np.mean(dm[CONF])); r['sd_conf'] = float(np.std(dm[CONF]))
        out.write(json.dumps(dict(tag=x['tag'], J=x['J'], **r)) + '\n')
        print(x['tag'][-50:], {k: round(v, 5) for k, v in r.items()})
