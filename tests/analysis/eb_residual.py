# 11-23: size of the additive model's error vs the measurement (document) noise, the two variances that decide empirical-Bayes
# shrinkage of measured J toward the additive prediction (Efron 2011, selection bias / Tweedie). y = ln J (stored, search documents);
# x = ln(J_ref4 + sum_m d_m(b_m)) from the per-module JSD table (search protocol, all-4-bit reference). Reports the residual sd
# of y on x per memory decile, and the paired-difference document noise SE from the per-document finals (2611220900_jr4k).
import os, sys, json, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
from utils.price_adj import PriceAdj, GRP
m = os.environ.get('M', 'Qwen3-8B'); cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
P = PriceAdj(f'tests/analysis/jr_rates_nv6_{m}.json')
def add(a):
    s = sum(P.dw(mod, l, a['q']['w'][mod][l]) for mod in GRP for l in range(P.L))
    for kind, kk in (('ke', 'k'), ('ve', 'v')):
        s += sum(P.dkv(kind, l, a['q'][kk][l], a['p'][kk][l]) for l in range(P.L))
    return s
A = json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']
mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
X = np.array([add(e[0]) for e in A]); Y = np.log([float(e[1]) for e in A]); M = np.array([mem(e[0]) for e in A])
ref4 = min((float(e[1]) for e in A if all(v == 4 for k in e[0]['q']['w'] for v in e[0]['q']['w'][k])), default=None)
print(f'{m}: {len(A)} archive configs; all-4-bit-W J {ref4}')
ok = X > -0.5 * np.exp(Y.min())
for off in ([ref4] if ref4 else []) + [np.exp(Y).min() * 0.5]:
    x = np.log(np.maximum(X + off, 1e-6)); b = np.polyfit(x, Y, 1); r = Y - np.polyval(b, x)
    print(f'  offset {off:.4f}: slope {b[0]:.3f}, residual sd {r.std():.3f} (ln units)')
    for q in np.array_split(np.argsort(M), 5):
        print(f'    memory {M[q].min():.2f}-{M[q].max():.2f} GiB: residual sd {r[q].std():.3f}, n {len(q)}')
J4 = {}
for f in glob.glob(f'save/awq_table/2611220900_jr4k/{m}/shard*.jsonl'):
    for x in map(json.loads, open(f)): J4[x['id']] = np.log(np.array(x['J']))
se = [ (J4[k] - J4['knap:' + k[3:]]).std(ddof=1) / 4 for k in J4 if k.startswith('S0:') and 'knap:' + k[3:] in J4]
print(f'  paired document-noise SE of a ln J difference: median {np.median(se):.4f}, max {max(se):.4f}')
