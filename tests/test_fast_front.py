"""2026-10-16: the two exact predictor speed-ups vs the previous code, on a real archive (Qwen moo4_reg, n = 10k):
(a) distinct-member tables vs the n-column product: max |difference| over 64 KV members, time of all tables;
(b) the exact 4-D and 3-D predicted fronts computed both ways: sizes, symmetric difference, time.
python tests/test_fast_front.py <model> <arm>"""
import sys, json, time, os, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'tests')
import torch
from tests.dbs_search import load
from tests.elite_search import _BlockSEGP
m = sys.argv[1] if len(sys.argv) > 1 else 'Qwen2.5-7B-Instruct'; arm = sys.argv[2] if len(sys.argv) > 2 else 'moo4_reg'
cfg = json.load(open('config/llama.json' if 'Llama' in m else 'config/qwen2.json'))[m]; nb = int(cfg['n_block'])
LIN = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']; ATT, MLP = LIN[:4], LIN[4:]
numel = {k: v[0] * v[1] for k, v in cfg['linear_shape'].items()}; tot = sum(numel[n] for n in LIN) * nb
a = json.load(open(f'save/awq_table/bo3/{m}_eps/iter_200.stats'))['elite_search']
SA, SM, SK = (load(a[k])[1] for k in ('attn_stats', 'mlp_stats', 'kv_stats'))
akey = lambda x: json.dumps({n: x['q']['w'][n] for n in ATT}, sort_keys=True); mkey = lambda x: json.dumps({n: x['q']['w'][n] for n in MLP}, sort_keys=True)
kkey = lambda x: json.dumps([x['q']['k'], x['q']['v'], x['p']], sort_keys=True)
ia = {akey(e[0]): i for i, e in enumerate(SA)}; im = {mkey(e[0]): i for i, e in enumerate(SM)}; ik = {kkey(e[0]): i for i, e in enumerate(SK)}
ca = np.array([sum(numel[n] * b for n in ATT for b in e[0]['q']['w'][n]) for e in SA]) / tot
cm = np.array([sum(numel[n] * b for n in MLP for b in e[0]['q']['w'][n]) for e in SM]) / tot; ck = np.array([e[2] for e in SK])
gA = np.array([[e[0]['q']['w'][n][l] for l in range(nb) for n in ATT] for e in SA], float)
gM = np.array([[e[0]['q']['w'][n][l] for l in range(nb) for n in MLP] for e in SM], float)
ko = sorted({tuple(x) for e in SK for x in e[0]['q']['k']}); vo = sorted({tuple(x) for e in SK for x in e[0]['q']['v']})
gK = np.array([[v for l in range(nb) for v in (ko.index(tuple(e[0]['q']['k'][l])), vo.index(tuple(e[0]['q']['v'][l])), e[0]['p']['k'][l], e[0]['p']['v'][l])] for e in SK], float)
un = lambda G: (G - G.min(0)) / np.maximum(G.max(0) - G.min(0), 1e-9)
A_ = json.load(open(f'save/awq_table/bo3/{m}_eps_{arm}/iter_200.stats'))['archive']
ok_ = [e for e in A_ if e[1] > 0 and akey(e[0]) in ia and mkey(e[0]) in im and kkey(e[0]) in ik]
D = np.array([(ia[akey(e[0])], im[mkey(e[0])], ik[kkey(e[0])]) for e in ok_]); Y = np.log(np.array([e[1] for e in ok_]))
dev = 'cuda'; torch.backends.cuda.matmul.allow_tf32 = False; sync = torch.cuda.synchronize
gp = _BlockSEGP(un(gA), un(gM), un(gK), dev); t0 = time.time(); gp.fit(D, Y); sync()
print(f'{m} {arm}: n={len(Y)}, distinct attention {gp.KA_u.shape[1]} / MLP {gp.KM_u.shape[1]}; GP fit {time.time() - t0:.1f}s; GPU {torch.cuda.get_device_name(0)}', flush=True)
def tabs(distinct):
    os.environ['GP_DISTINCT'] = '1' if distinct else '0'; sync(); t0 = time.time()
    for k in range(len(SK)): gp.table(k)
    sync(); return time.time() - t0
ks = np.random.default_rng(0).choice(len(SK), 64, replace=False)
os.environ['GP_DISTINCT'] = '0'; old = [gp.table(int(k)).clone() for k in ks]
os.environ['GP_DISTINCT'] = '1'; new_ = [gp.table(int(k)).clone() for k in ks]
# float64 reference of the same posterior mean (old formula, every factor in double)
KA64, KM64, KK64, w64 = gp.KA.double(), gp.KM.double(), gp.KK.double(), gp.w0.double()
ref = [float(gp.ym) + (KA64 * (w64 * KK64[int(k)])) @ KM64.T for k in ks]
e_old = max(float((o.double() - r).abs().max()) for o, r in zip(old, ref)); e_new = max(float((n_.double() - r).abs().max()) for n_, r in zip(new_, ref))
print(f'  tables vs float64 reference: max |old - ref| {e_old:.2e}, max |new - ref| {e_new:.2e} (GP noise sd {float(torch.exp(gp.th[4])):.4f}); '
      f'all {len(SK)} tables old {tabs(False):.1f}s, new {tabs(True):.1f}s', flush=True)
mk_ = {}
for t, v in zip(D, Y): mk_.setdefault(int(t[2]), []).append((int(t[0]) * len(SM) + int(t[1]), float(v)))
def zt(k):
    Z = gp.table(k).reshape(-1)
    if k in mk_: Z[torch.as_tensor([i for i, _ in mk_[k]], device=dev)] = torch.as_tensor([v for _, v in mk_[k]], device=dev, dtype=Z.dtype)
    return Z
_, gKr = np.unique(np.round(ck, 9), return_inverse=True)
def sweep(D4, sorted3):
    if D4:
        _, gAr = np.unique(np.round(ca, 9), return_inverse=True); _, gMr = np.unique(np.round(cm, 9), return_inverse=True)
        nA, nM = int(gAr.max()) + 1, int(gMr.max()) + 1; cell = torch.as_tensor(gAr[:, None] * nM + gMr[None, :], device=dev).reshape(-1); ncell = nA * nM
    else:
        _, gW = np.unique(np.round(ca[:, None] + cm[None, :], 9).ravel(), return_inverse=True); ncell = int(gW.max()) + 1; cell = torch.as_tensor(gW, device=dev)
        order = torch.as_tensor(np.argsort(gW, kind='stable'), device=dev); gs_ = torch.as_tensor(gW, device=dev)[order]; run_end = torch.searchsorted(gs_, gs_, right=True) - 1
    Rr = torch.full((len(order) if (not D4 and sorted3) else ncell,), float('inf'), device=dev); out = []
    for g in range(int(gKr.max()) + 1):
        ks_ = np.flatnonzero(gKr == g); cache = {}
        if D4 or not sorted3:
            c_ = torch.full((ncell,), float('inf'), device=dev)
            for k in ks_: Z = zt(int(k)); c_.scatter_reduce_(0, cell, Z, reduce='amin'); cache[int(k)] = Z
            P = c_.reshape(nA, nM).cummin(0)[0].cummin(1)[0].reshape(-1) if D4 else c_.cummin(0)[0]
            Rr = torch.minimum(Rr, P); thr = Rr[cell]
        else:
            gmin = None
            for k in ks_: Z = zt(int(k)); Zs = Z[order]; gmin = Zs if gmin is None else torch.minimum(gmin, Zs); cache[int(k)] = Z
            Rr = torch.minimum(Rr, gmin.cummin(0)[0][run_end]); thr = torch.empty_like(Rr); thr[order] = Rr
        for k in ks_:
            Z = cache[int(k)]; okk = ~(thr < Z)
            if int(k) in mk_: okk[torch.as_tensor([i for i, _ in mk_[int(k)]], device=dev)] = False
            ix = torch.nonzero(okk).ravel()
            if len(ix): out.append((ix + int(k) * len(SA) * len(SM)).cpu())
    return set(torch.cat(out).numpy().tolist()) if out else set()
for D4 in (True, False):
    res = {}
    for lab, distinct, s3 in (('old', False, False), ('new', True, False)):
        os.environ['GP_DISTINCT'] = '1' if distinct else '0'; sync(); t0 = time.time(); F = sweep(D4, s3); sync(); res[lab] = (F, time.time() - t0)
    print(f'  {"4-D" if D4 else "3-D"} exact front: old {res["old"][1]:.1f}s {len(res["old"][0])} configs, new {res["new"][1]:.1f}s '
          f'{len(res["new"][0])} configs, symmetric difference {len(res["old"][0] ^ res["new"][0])}', flush=True)
