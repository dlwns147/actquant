"""E-0163: one unexplained code (HX1017 layer 1, t = 3, item 3, head 14, 8-bit, element (10, 78)): the same packed tile through the whole-tile packed encoder with several options,
and the reference; prints codes, factors and the float32 products. usage: dbgdet2.py cap plan layer t item head elemK elemV"""
import sys, torch
import ref163 as RF
import fq161 as fq125, gdn126s as G, gdn126 as G0, packed98 as P, gdn159 as G9
import st163
cap, planf = sys.argv[1:3]; j, TT, item, head, ek, ev = [int(x) for x in sys.argv[3:9]]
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
t = TT
d2 = {n_: v.clone() for n_, v in d.items()}; run_pk(d2, t, chk=True); tile = Xs.view(R, H, K, V).clone()
d3 = {n_: v.clone() for n_, v in d.items()}; run_pk(d3, t); Z3, RR3, CC3 = G9.dense_parts(L, d3)
dec, rf, cc, zz = RF.fit_parts(tile, bw, L.w)
print('packed in-kernel z', float(Z3[item, head][ek, ev]), 'ref z', float(zz[item, head][ek, ev]), 'tile x', float(tile[item, head][ek, ev]), 'stored rf', float(RR3[item, head][ek, ev]), 'stored c', float(CC3[item, head][ev]))
S0t = tile.transpose(-1, -2).contiguous()
for FD in (1, 0):
    for NW in (2, 4, 8):
        dd = G9.new_state(L, R, dev); G9.init_state(S0t, L, dd, FD=FD, NW=NW); Zi, RRi, CCi = G9.dense_parts(L, dd)
        print('init_state FD', FD, 'NW', NW, 'z at element', float(Zi[item, head][ek, ev]), 'rf', float(RRi[item, head][ek, ev]), 'c', float(CCi[item, head][ev]), 'codes unequal vs ref on head-item', int((zz[item, head] != Zi[item, head]).sum()))
x_ = tile[item, head]
print('row', ek, 'mean|x|', float(x_[ek].abs().sum() / V), 'ref r', float(rf[item, head][ek, ev]), 'ref c', float(cc[item, head][ev]))
print('same-column x entries near: |y| 0.5 candidates in column', ev, [(int(i), float(x_[i, ev] / (rf[item, head][i, ev] * cc[item, head][ev]))) for i in range(K) if abs(abs(float(x_[i, ev] / (rf[item, head][i, ev] * cc[item, head][ev]))) - 0.5) < 1e-3])
