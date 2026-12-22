"""score190s1.py OUT_DIR RESULT.json: E-0190 stage 1 scorer (plan.md Stage 1; written before any output). OUT_DIR = .../E-0190/out/s1; HX, ST, SW, EX rows from E-0187/out/s6.
R = tokens from the boundary to </think>, truncated at 8,192, mean over the 3 seeds, paired by item; bootstrap over items 10,000, rng 0 (as score187s6.py).
RULE: CONTINUE iff HX - RSR >= 470 tokens (a third of 1,422) with CI lo > 0, else STOP. FLIP and BDR beside it: no part in the rule.
Contrast X_Y = X - Y: positive R = Y is shorter (HX_BDR = -(BDR - HX), BDR_RSR = -(RSR - BDR)). BDR rows (s1_b00 .. b04) may be missing altogether: then only RSR and FLIP are scored."""
import json, glob, sys
import numpy as np
from tokenizers import Tokenizer
A0 = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; TE = Tokenizer.from_file(A0 + 'models/q35_4b_w4awqclipstd_bf16/tokenizer.json').token_to_id('</think>'); NEED = 470; HOR = 8192
def load(files): return {(r['group'], r['meta']['arm'], r['meta']['s']): r for f in files for r in map(json.loads, open(f))}
N = load(sorted(glob.glob(sys.argv[1] + '/s1_[0-9][0-9].jsonl')) + sorted(glob.glob(sys.argv[1] + '/s1_b[0-9][0-9].jsonl'))); O = load(sorted(glob.glob(A0 + 'E-0187/out/s6/s6_[0-9][0-9].jsonl'))); I = sorted({k[0] for k in O}); assert len(I) == 80 and len(O) == 960, (len(I), len(O))
chk = {k: r for k, r in N.items() if k[1] == 'HX'}; new = {k: r for k, r in N.items() if k[1] != 'HX'}; ACT = dict(RSR='rsr', FLIP='rsrflip', BDR='bdr'); NW = ('RSR', 'FLIP') + (('BDR',) if any(k[1] == 'BDR' for k in new) else ()); assert len(new) == 240 * len(NW) and len(chk) == 2 and set(new) == {(i, a, s) for i in I for a in NW for s in range(3)}, (len(new), len(chk))
for (i, a, s), r in new.items():
    h = O[i, 'HX', s]; t = h['t_b']; assert r['t_b'] == t and r['seed'] == h['seed'] and r['n_end'] == h['n_end'] == t + HOR and r['prompt_ids'] == h['prompt_ids'] and r['gen'][:t] == h['gen'][:t] and r['sched'] == [[t, [ACT[a]]]], (i, a, s)
def q(r): g = r['gen'][r['t_b']:]; return (min(g.index(TE), HOR) if TE in g else HOR, float(TE in g))
R = {**O, **new}; AR = ('EX', 'SW', 'ST', 'HX', *NW); M = {a: np.array([[np.mean([q(R[i, a, s])[c] for s in range(3)]) for c in (0, 1)] for i in I]) for a in AR}; ix = np.random.default_rng(0).integers(0, 80, (10000, 80))
def ci(d): b = d[ix].mean(1); return [round(float(v), 3) for v in (d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))]
C = dict(HX_RSR=('HX', 'RSR'), HX_FLIP=('HX', 'FLIP'), FLIP_RSR=('FLIP', 'RSR'), RSR_ST=('RSR', 'ST'), FLIP_ST=('FLIP', 'ST'), HX_ST=('HX', 'ST'))
if 'BDR' in NW: C.update(HX_BDR=('HX', 'BDR'), BDR_RSR=('BDR', 'RSR'), BDR_ST=('BDR', 'ST'), FLIP_BDR=('FLIP', 'BDR'))
o = dict(arms={a: dict(R=float(M[a][:, 0].mean()), closed=float(M[a][:, 1].mean())) for a in AR}, contrasts={c: dict(R=ci(M[x][:, 0] - M[y][:, 0]), closed=ci(M[x][:, 1] - M[y][:, 1])) for c, (x, y) in C.items()})
d = o['contrasts']['HX_RSR']['R']; o['rule'] = f'HX - RSR >= {NEED} and CI lo > 0'; o['verdict'] = 'CONTINUE' if d[0] >= NEED and d[1] > 0 else 'STOP'; ws = M['HX'][:, 0] - M['ST'][:, 0]
o['share_of_later_writes_cost_removed'] = {a: round(float((M['HX'][:, 0] - M[a][:, 0]).mean() / ws.mean()), 3) for a in NW}
def first(a, b): return next((n for n, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
o['hx_reproduces'] = {f'{k[0]}_s{k[2]}': dict(same_text=r['gen'] == O[k]['gen'], new_tokens=len(r['gen']) - r['t_b'], first_different_new_token=(lambda f: None if f is None else f - r['t_b'])(first(r['gen'], O[k]['gen'])), R=[q(r)[0], q(O[k])[0]]) for k, r in chk.items()}
if not all(v['same_text'] for v in o['hx_reproduces'].values()): o['note'] = 'stored HX rows did NOT reproduce token for token: the comparison is then between runs with equal seeds but other numerics; read hx_reproduces before the verdict'
z = [np.load(f + '.rsr.npz') for p in ('[0-9][0-9]', 'b[0-9][0-9]') for f in sorted(glob.glob(sys.argv[1] + f'/s1_{p}.jsonl'))]; o['kernel'] = {}
for n in [ACT[a] for a in NW]:
    w = np.concatenate([x['writes'][x['kind'] == n] for x in z]); st = np.concatenate([x['st'][x['kind'] == n] for x in z]); assert len(w) == 240 and all(float(x['lam']) == 32 for x in z) and all(abs(float(x['eps']) - 0.2) < 1e-9 for x in z if 'eps' in x); o['kernel'][n] = dict(writes=int(w.sum()), codes_changed=round(float(st[..., 0].sum() / (w.sum() * st.shape[1] * st.shape[2])), 4), error_energy_ratio=round(float(st[..., 2].sum() / st[..., 1].sum()), 3))
json.dump(o, open(sys.argv[2], 'w'), indent=1); print(json.dumps(o, indent=1))
