"""2026-10-15: exactness and speed of the low-rank KV factorisation of the whole-product scoring (_BlockSEGP.prepare_tables)
against the exact tables. GP fitted on a real archive (the ts3_ent arm, entropy-mix objective) at n = 4k / 10k:
max |error| of 64 random KV tables, time of one full scoring pass over every KV member, and the exact 4-D predicted
front computed both ways (size, symmetric difference).  python tests/test_lowrank_table.py <model>"""
import sys, json, time, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'tests')
import torch
from tests.dbs_search import load
from tests.elite_search import _BlockSEGP
m = sys.argv[1] if len(sys.argv) > 1 else 'Llama-3.1-8B-Instruct'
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
A_ = json.load(open(f'save/awq_table/bo3/{m}_eps_ts3_ent/iter_200.stats'))['archive']
D = np.array([(ia[akey(e[0])], im[mkey(e[0])], ik[kkey(e[0])]) for e in A_ if e[1] > 0 and akey(e[0]) in ia and mkey(e[0]) in im and kkey(e[0]) in ik])
Y = np.array([np.log(e[1]) for e in A_ if e[1] > 0 and akey(e[0]) in ia and mkey(e[0]) in im and kkey(e[0]) in ik])
dev = 'cuda'; torch.backends.cuda.matmul.allow_tf32 = False
print(f'{m}: eps {len(SA)} x {len(SM)} x {len(SK)}; {len(Y)} measured; GPU {torch.cuda.get_device_name(0)}', flush=True)
_, gAr = np.unique(np.round(ca, 9), return_inverse=True); _, gMr = np.unique(np.round(cm, 9), return_inverse=True); _, gKr = np.unique(np.round(ck, 9), return_inverse=True)
nA_, nM_ = int(gAr.max()) + 1, int(gMr.max()) + 1; cell = torch.as_tensor(gAr[:, None] * nM_ + gMr[None, :], device=dev).reshape(-1)
def front(gp, Dm, ym):
    mk = {}
    for t, v in zip(Dm, ym): mk.setdefault(int(t[2]), []).append((int(t[0]) * len(SM) + int(t[1]), float(v)))
    def zt(k):
        Z = gp.table(k).reshape(-1)
        if k in mk: Z[torch.as_tensor([i for i, _ in mk[k]], device=dev)] = torch.as_tensor([v for _, v in mk[k]], device=dev, dtype=Z.dtype)
        return Z
    Rr = torch.full((nA_ * nM_,), float('inf'), device=dev); out = []
    for g in range(int(gKr.max()) + 1):
        ks = np.flatnonzero(gKr == g); c_ = torch.full((nA_ * nM_,), float('inf'), device=dev); cache = {}
        for k in ks:
            Z = zt(int(k)); c_.scatter_reduce_(0, cell, Z, reduce='amin'); cache[int(k)] = Z if len(ks) <= 16 else None
        Rr = torch.minimum(Rr, c_.reshape(nA_, nM_).cummin(0)[0].cummin(1)[0].reshape(-1)); thr = Rr[cell]
        for k in ks:
            Z = cache.get(int(k)); Z = zt(int(k)) if Z is None else Z; ok = ~(thr < Z)
            if int(k) in mk: ok[torch.as_tensor([i for i, _ in mk[int(k)]], device=dev)] = False
            ix = torch.nonzero(ok).ravel()
            if len(ix): out.append((ix + int(k) * len(SA) * len(SM)).cpu())
    return set(torch.cat(out).numpy().tolist())
rng = np.random.default_rng(0)
for n in (4000, 10000):
    if n > len(Y): break
    sel = rng.choice(len(Y), n, replace=False); gp = _BlockSEGP(un(gA), un(gM), un(gK), dev)
    t0 = time.time(); gp.fit(D[sel], Y[sel]); torch.cuda.synchronize(); tf = time.time() - t0
    ks = rng.choice(len(SK), 64, replace=False); EX = [gp.table(int(k)) for k in ks]
    torch.cuda.synchronize(); t0 = time.time(); r = gp.prepare_tables(); torch.cuda.synchronize(); tp = time.time() - t0
    err = max(float((gp.table(int(k)) - E_).abs().max()) for k, E_ in zip(ks, EX)) if gp.P is not None else 0.0
    torch.cuda.synchronize(); t0 = time.time(); F_lr = front(gp, D[sel], Y[sel]); torch.cuda.synchronize(); t_lr = time.time() - t0
    P_, B_ = gp.P, gp.B; gp.P = None; gp.B = None
    torch.cuda.synchronize(); t0 = time.time(); F_ex = front(gp, D[sel], Y[sel]); torch.cuda.synchronize(); t_ex = time.time() - t0
    print(f'  n={n}: GP fit {tf:.1f}s (noise sd {float(torch.exp(gp.th[4])):.4f}); KV rank {r} of {len(SK)} (prepare {tp:.1f}s, '
          f'B {0 if P_ is None else B_.numel() * 4 / 2**30:.1f} GiB); max |table error| {err:.2e}; exact front: exact tables {t_ex:.1f}s '
          f'{len(F_ex)} configs, low-rank {t_lr:.1f}s {len(F_lr)} configs, symmetric difference {len(F_ex ^ F_lr)}', flush=True)
