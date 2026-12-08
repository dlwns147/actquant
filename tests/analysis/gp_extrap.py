# 11-26 (zero GPU) CAN THE GENOME SURROGATE SEE OUTSIDE THE STAGE-2 SPACE? Prerequisite for a one-stage genome search (EvoPress-style
# moves beyond the product of stage-1 sets): fit a genome-input GP (Matern-5/2 + white noise, as product_bo3; hyperparameters by
# marginal likelihood) on 3,000 configs of the plain-J archive (in-space), predict ln J of (a) 500 held-out in-space configs (control)
# and (b) the 10 knapsack-FP16 picks + 10 knapJ picks (out-of-space; J measured on the same 16 documents, A100 shards). Report RMSE,
# standardized error |err| / sd, and whether the GP orders knapsack vs our pick at each budget like the measurement.
import os, sys, json, glob, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
m = 'Qwen3-8B'; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; cfg = json.load(open('config/qwen3.json'))[m]; nL = int(cfg['n_block'])
LIN = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
def gx(x):
    return np.r_[[x['q']['w'][n][l] for l in range(nL) for n in LIN],
                 [v for l in range(nL) for v in (x['q']['k'][l][0], np.log2(x['q']['k'][l][1]), x['q']['v'][l][0], np.log2(x['q']['v'][l][1]), x['p']['k'][l], x['p']['v'][l])]].astype(float)
A = json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']
X = np.array([gx(e[0]) for e in A]); y = np.log([float(e[1]) for e in A]); rg = np.random.default_rng(0); p = rg.permutation(len(y)); tr, te = p[:3000], p[3000:3500]
step = np.array([1.0] * (7 * nL) + [1.0, 1.0, 1.0, 1.0, 16.0, 16.0] * nL)   # one level of each genome entry (bits, log2 group, pruned dims)
mu, sd = X[tr].mean(0), np.maximum(X[tr].std(0), step); Z = lambda Q: (Q - mu) / sd     # v2: a dim constant in training no longer explodes
const = X[tr].std(0) == 0; print(f'  genome dims constant over the 3,000 training configs: {int(const.sum())} of {X.shape[1]}')
gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=10.0, nu=2.5) + WhiteKernel(1e-3), normalize_y=True, n_restarts_optimizer=0, random_state=0).fit(Z(X[tr]), y[tr])
print(f'== {m}: GP on {len(tr)} in-space configs, kernel {gp.kernel_}')
pm, ps = gp.predict(Z(X[te]), return_std=True); e = pm - y[te]
print(f'  (a) held-out in-space: RMSE {np.sqrt(np.mean(e ** 2)):.4f} ln J | median |err|/sd {np.median(abs(e) / ps):.2f} | y sd {y[te].std():.3f}')
# knapsack picks: arch + measured J from the A100 shards (same 16 documents)
ids = {}
for f in glob.glob(f'save/awq_table/2611220900_jr4k/{m}/shard*.jsonl') + glob.glob(f'save/awq_table/2611231400_longJ/{m}/shard*.jsonl'):
    for x in map(json.loads, open(f)): ids[x['id'].replace('knapJ:16384:', 'knapJ:')] = (x, float(np.mean(x['J'])))
B = [r['budget'] for r in csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))]
KN = {int(r['idx']): json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611101700_{m}_{T}_finals/archs.csv'))}
KJ = {int(r['idx']): json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611230400_{m}_{T}_knapJ/archs.csv'))}
def Jof(pre, b):
    v = [J for k, (x, J) in ids.items() if k.split(':')[0] == pre and abs(float(k.split(':')[1]) - float(b)) < 0.002]; return v[0] if v else None
out = []
for i, b in enumerate(B):
    for nm, a_, pre in (('knapsack', KN.get(2 * i + 1), 'knap'), ('knapJ', KJ.get(i), 'knapJ')):
        J = Jof(pre, b)
        if a_ is None or J is None: continue
        g_ = gx(a_); pm_, ps_ = gp.predict(Z(g_[None]), return_std=True); out.append((f'{nm} {b} (differs from training range at {int(((g_ < X[tr].min(0)) | (g_ > X[tr].max(0))).sum())} dims)', np.log(J), pm_[0], ps_[0]))
if out:
    e2 = np.array([o[2] - o[1] for o in out]); s2 = np.array([o[3] for o in out])
    print(f'  (b) out-of-space knapsack / knapJ picks (n {len(out)}): RMSE {np.sqrt(np.mean(e2 ** 2)):.4f} ln J | mean err {e2.mean():+.4f} | median |err|/sd {np.median(abs(e2) / s2):.2f} | predictive sd {np.median(s2):.4f} vs in-space {np.median(ps):.4f}')
    for o in out: print(f'     {o[0]:22s} measured {o[1]:+.3f} predicted {o[2]:+.3f} +- {o[3]:.3f}')
