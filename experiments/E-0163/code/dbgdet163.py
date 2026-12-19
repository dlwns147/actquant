"""E-0163: determinism / tile check of the packed step for one case. usage: dbgdet163.py cap plan layer t item head elemK elemV reps"""
import sys, torch
import ref163 as RF
import fq161 as fq125, gdn126s as G, gdn126 as G0, packed98 as P, gdn159 as G9
import st163
cap, planf = sys.argv[1:3]; j, TT, item, head, ek, ev, reps = [int(x) for x in sys.argv[3:10]]
dev = 'cuda'; C = torch.load(cap, map_location='cpu'); R = len(C['layers']); M = 8
fq125.load_plan(planf); bits, wt = fq125.S['plan'][j]; L = G0.Lay(bits, wt, dev); bw = torch.tensor(L.bits, device=dev, dtype=torch.int32)
lay = [C['layers'][r][j] for r in range(R)]; A_log = lay[0]['A_log'].to(dev); dtb = lay[0]['dt_bias'].to(dev)
S0 = torch.stack([x['S0'] for x in lay]).to(dev).float().contiguous(); H, V, K = S0.shape[1:]
st_ = lambda n: torch.stack([x[n][:TT + 1].reshape(TT + 1, *x[n].shape[1:]) for x in lay], 1).to(dev)
qa, ka, va, aa, ba = st_('q'), st_('k'), st_('v'), st_('a').reshape(TT + 1, R, H), st_('b').reshape(TT + 1, R, H); HK = qa.shape[2]
gg = (-A_log.float().exp() * torch.nn.functional.softplus(aa.float() + dtb.float())).contiguous(); bb = ba.float().sigmoid().contiguous()
per = st163.mkper([c for c, _ in L.xcls]); Xs = torch.empty(R * H, K, V, device=dev)
def run_pk(d, t, chk=False):
    o = torch.empty(R * H, V, dtype=torch.bfloat16, device=dev)
    G.step(qa[t].reshape(R * HK, K).contiguous(), ka[t].reshape(R * HK, K).contiguous(), va[t].reshape(R * H, V).contiguous(), gg[t].reshape(-1), bb[t].reshape(-1), o, L, d, Xs, L.xcls, True, R, H, HK, K, V, M, per=per, chk=chk)
    return o
d = G9.new_state(L, R, dev); G9.init_state(S0, L, d, FD=1)
for t in range(TT): run_pk(d, t)
t = TT; zs = []; xs = []
for rep in range(reps):
    dd = {n_: v.clone() for n_, v in d.items()}; run_pk(dd, t, chk=(rep % 2 == 1)); Z, RR, CC = G9.dense_parts(L, dd)
    zs.append(Z[item, head].clone()); xs.append((Xs.view(R, H, K, V)[item, head][ek, ev].item(), Z[item, head][ek, ev].item(), RR[item, head][ek, ev].item(), CC[item, head][ev].item(), 'chk' if rep % 2 == 1 else 'real'))
print('distinct code tiles over', reps, 'runs:', len({z.cpu().numpy().tobytes() for z in zs}), ' unequal elements vs run 0 (max):', max(int((z != zs[0]).sum()) for z in zs))
for x in xs[:6]: print(x)
# reference on the tile of the chk run
d2 = {n_: v.clone() for n_, v in d.items()}; run_pk(d2, t, chk=True); tile = Xs.view(R, H, K, V).clone()
dec, rf, cc, zz = RF.fit_parts(tile, bw, L.w)
d3 = {n_: v.clone() for n_, v in d.items()}; run_pk(d3, t); Z3, RR3, CC3 = G9.dense_parts(L, d3)
print('element tile x', float(tile[item, head][ek, ev]), 'ref z', float(zz[item, head][ek, ev]), 'packed z', float(Z3[item, head][ek, ev]), 'codes unequal on this head-item', int((zz[item, head] != Z3[item, head]).sum()))
