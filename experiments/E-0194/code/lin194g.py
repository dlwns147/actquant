"""lin194g.py (step 32) = lin194r.py in free generation, the loss of old content only WHILE THINKING: a row's loss is multiplied by m[row], 1 until </think> (248069) is the newest token, 0 from the write of that token on. m is one tensor written in place (the CUDA graph replays its address); acc counts, inside the graph, the writes under the law"""
import sys, json, numpy as np, torch
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0191/code'); import lin191 as L1
R = json.load(open(sys.argv[sys.argv.index('--spec') + 1]))['rows']; A = np.zeros((len(R), 24, 32), np.float32)
for r, x in enumerate(R):
    for l, h in x['meta']['heads']: A[r, l, h] = L1.CO['a'][l, h]
assert not L1.CO['b'].any() and not L1.CO['c'].any()
def step_lin(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a):
    f = d['f32']; n, H = f.shape[:2]; assert f.shape[2:] == (128, 128) and n == m == len(R); dev = f.device
    if j not in L1.ST:
        i = L1.ORD[j]; r, h = np.nonzero(A[:, i]); L1.ST[j] = dict(r=torch.tensor(r, device=dev), h=torch.tensor(h, device=dev), P=torch.zeros(len(r), L1.M_, 128, device=dev), V=torch.zeros(len(r), L1.M_, 128, device=dev), a=torch.tensor(A[r, i, h], device=dev), z=torch.zeros(len(r), device=dev))
    q = L1.ST[j]; r, h = q['r'], q['h']
    MK['acc'][L1.ORD[j]].add_(MK['m'])
    if r.numel() == 0: return L1.s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a)
    F = f.view(n, H, 128, 128); Sb = F[r, h]; out = L1.s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a)
    k = kc.reshape(n, -1, 128).float(); k = k / (k.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() if l2 else k; k = k.repeat_interleave(H // k.shape[1], 1)[r, h]; Sn = F[r, h]
    L1.law(Sb, Sn, q['P'], q['V'], k, gc.float().reshape(n, H)[r, h].exp(), bc.float().reshape(n, H)[r, h], vc.float().reshape(n, H, 128)[r, h], q['a'] * MK['m'][r], q['z'], q['z'], (d['mode'] == 0).float()[r]); F[r, h] = Sn; return out
MK = {}; b1 = L1.build
def build(*a, **k):
    eng, ctx = b1(*a, **k); st = eng.step
    def step(sl, toks, m=None):
        n = len(R); dv = next(iter(sl.state['S'].values()))['f32'].device
        if not MK: MK.update(m=torch.ones(n, device=dv), acc=torch.zeros(24, n, device=dv), on=np.ones(n, bool), want=np.zeros(n))
        for r in range(n):
            it = sl.items[r]
            if it is None: continue
            if MK['on'][r] and it['_gen'] and it['_gen'][-1] == 248069: MK['on'][r] = False; MK['m'][r] = 0.
            MK['want'][r] += MK['on'][r]
        return st(sl, toks, m)
    eng.step = step; return eng, ctx
if __name__ == '__main__':
    L1.BN.ls126.step_ls = step_lin; L1.BN.EI.build = build; L1.BN.main(); acc = MK['acc'].cpu().numpy(); acc = acc[acc.max(1) > 0]; ended = ~MK['on']
    print(f"[lin194g] {L1.PLAN} rows {len(R)} layers {len(L1.ST)}; rows whose thinking ended {int(ended.sum())}; writes under the law in the graph minus wanted, over those rows: {np.abs(acc[:, ended] - MK['want'][ended]).max() if ended.any() else -1:.0f} at most", flush=True)
