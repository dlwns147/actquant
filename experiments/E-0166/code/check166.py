"""E-0166 stop-rule check: (1) ref163.selftest (frozen self-checks), (2) the layout used here (selected heads x 5 widths, 12 or 1 trace rows) against the layout of rep165 (all 32 heads x widths 2,3) on the same inputs: tile, queue and read bit for bit after 300 steps."""
import sys, json, torch
sys.path.insert(0, '/SSD/actquant_rloop/E-0163/code')
import ref163 as RF
print('selftest (fit mismatches, enc8 mismatches):', RF.selftest())
def norm_pre(q, k, Kd, Hn): return q.float() * Kd ** -0.5, k.float()
RF.norm_qk = norm_pre
dev = 'cuda'; KD = 128; M = 8; j = 5; tr = [0, 1]; STEPS = 300; NIN = 16
H = json.load(open('/SSD/actquant_rloop/E-0166/heads166.json')); hs = sorted(set(h for l, h in H['sampled'] if l == j))
plan = torch.load('/SSD/actquant_rloop/E-0128/p73/conv/plan_HX1017.pt', map_location='cpu', weights_only=False); w_all = plan['plan'][sorted(plan['plan'])[j]][1].float().to(dev)
C = [torch.load(f'/SSD/actquant_rloop/E-0166/cap/t{k}_L{j}.pt', map_location='cpu', weights_only=False) for k in tr]
def st(n, sl=slice(0, NIN + STEPS + 1)): return torch.stack([c[n][sl] for c in C]).to(dev)
Q, K, V, G, B = st('q'), st('k'), st('v'), st('g'), st('beta'); S0 = torch.stack([c['S0'] for c in C]).to(dev).transpose(-1, -2).contiguous()
def run(rows, heads, widths):
    N = len(rows); hp = torch.tensor([h for h in heads for b in widths], device=dev); bp = torch.tensor([b for h in heads for b in widths], device=dev, dtype=torch.int32)
    w = w_all[hp].contiguous(); O = RF.fit_parts(S0[rows][:, hp].contiguous(), bp, w)[0]; P = len(hp)
    Pq = torch.zeros(N, M, P, KD, device=dev); Vq = torch.zeros(N, M, P, KD, device=dev); kvi = hp // 2; outs = []
    for t in range(NIN, NIN + STEPS):
        r = RF.step(O, Pq, Vq, Q[rows, t][:, kvi], K[rows, t][:, kvi], V[rows, t][:, hp], G[rows, t][:, hp], B[rows, t][:, hp], bp, w)
        O = r['On']; Pq = torch.stack([r['Rr'][i + 1][0] for i in range(M - 1)] + [r['pc'][0]], 1); Vq = torch.cat([Vq[:, 1:], r['vc'][0][:, None]], 1); outs.append(r['o'])
    return hp.cpu(), bp.cpu(), O, Pq, Vq, torch.stack(outs)
def pick(res, h, b):
    hp, bp, O, Pq, Vq, o = res; i = int(((hp == h) & (bp == b)).nonzero()[0]); return O[:, i], Pq[:, :, i], Vq[:, :, i], o[:, :, i]
A = run([0, 1], list(range(32)), [2, 3])            # layout of rep165 (pseudo-heads: all 32 heads x widths 2,3)
Bz = run([0, 1], hs, [2, 3, 4, 6, 8])               # layout here
C1 = run([0], hs, [2, 3, 4, 6, 8])                  # one trace row only
bad = 0
for h in hs:
    for b in (2, 3):
        a_, b_ = pick(A, h, b), pick(Bz, h, b); c_ = pick(C1, h, b)
        d = [float((x - y).abs().max()) for x, y in zip(a_, b_)]
        d1 = [float((b_[0][:1] - c_[0]).abs().max()), float((b_[1][:1] - c_[1]).abs().max()), float((b_[2][:1] - c_[2]).abs().max()), float((b_[3][:, :1] - c_[3]).abs().max())]
        print(f'head {h} width {b}: max|diff| tile/queueP/queueV/read vs rep165 layout {d}; vs 1-row batch {d1}')
        bad += sum(x != 0 for x in d)
print('layout mismatches (nonzero):', bad)
