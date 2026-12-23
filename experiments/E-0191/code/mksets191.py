"""mksets191.py: token sets of step 1b, frozen before any output. C = reconsideration cues by meaning (no But / So / Let / check, which are ambiguous). N = neutral word tokens matched to C in total frequency, mean |log p_D - log p_H| and entropy over the 800 swap paths; no outcome is read. container CPU -> /SSD/actquant_rloop/E-0191/specs/sets.json"""
import json, numpy as np, re
from transformers import AutoTokenizer
P = '/SSD/actquant_rloop/'; T = AutoTokenizer.from_pretrained(P + 'models/q35_4b_w4awqclipstd_bf16'); M = P + 'E-0191/out/mix/'
W = ['wait', 'hmm', 'hmmm', 'alternatively', 'actually', 'recheck', 're', 'double', 'reconsider']; C = sorted({t[0] for w in W for v in (w, w.capitalize()) for s in ('', ' ') for t in [T.encode(s + v, add_special_tokens=False)] if len(t) == 1 and s + v != 're'})
V = 260000; n = np.zeros(V); ad = np.zeros(V); sd = np.zeros(V); en = np.zeros(V); cell = {c: np.zeros(V) for c in ('hH_rD', 'hD_rH')}
for k in (0, 1):
    for g in range(4):
        A, B = (np.load(f'{M}m{k}_{g}.{s}.npz') for s in 'AB'); X = [json.loads(l) for l in open(f'{M}m{k}_{g}.jsonl')]; ids = np.concatenate([x['gen'] for x in X]); m = (A['flags'] & 4) == 0; d = np.clip(B['lp'].astype(float) - A['lp'].astype(float), -20, 20); e = (A['ent'].astype(float) + B['ent']) / 2
        arm = np.repeat([x['meta']['arm'] == 'hH_rD' for x in X], [len(x['gen']) for x in X])
        for o, w in ((n, None), (ad, abs(d)), (sd, d), (en, e)): o += np.bincount(ids[m], None if w is None else w[m], V)
        for c, q in (('hH_rD', arm), ('hD_rH', ~arm)): cell[c] += np.bincount(ids[m & q], None, V)
tot = n.sum(); mean = lambda a, s: a[s].sum() / n[s].sum(); c = np.array(C); tgt = (mean(ad, c), mean(en, c)); bad = re.compile(r'^\s*(but|so|let|check|therefore|thus|hence|final|answer|verify|again|maybe|perhaps|however|or|yes|no|okay|ok|done|correct|then|now|implies|question|usually|ambiguity|seems|think)$', re.I)
cand = [i for i in np.nonzero(n > 300)[0] if i not in C and re.fullmatch(r'\s*[A-Za-z]{2,}', T.decode([i])) and not bad.match(T.decode([i]))]
z = sorted(cand, key=lambda i: abs(np.log(ad[i] / n[i] / tgt[0])) + abs(np.log(en[i] / n[i] / tgt[1]))); N = []; s = 0
for i in z:
    if s + n[i] <= n[c].sum() * 1.05: N.append(int(i)); s += n[i]
    if s > n[c].sum() * .97: break
N = sorted(N)
for name, S in (('C', c), ('N', np.array(N))): print(name, len(S), 'per 1,000 %.2f' % (1e3 * n[S].sum() / tot), '|d| %.3f signed %.3f entropy %.3f' % (mean(ad, S), mean(sd, S), mean(en, S)), {q: round(1e3 * v[S].sum() / v.sum(), 2) for q, v in cell.items()}, [(T.decode([i]), int(n[i])) for i in sorted(S, key=lambda i: -n[i])][:40])
json.dump(dict(C=C, N=N), open(P + 'E-0191/specs/sets.json', 'w'))
