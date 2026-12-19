"""E-0161 step 2/3/5: first divergence of packed (_sts) vs scored (fq _fdec) step from the identical saved logical state and queue.
usage: step2.py cap plan out.json layer t h1,h2,..."""
import sys, json, time, torch
sys.argv_ = sys.argv
cap, planf, outf = sys.argv[1:4]; j = int(sys.argv[4]); TT = int(sys.argv[5]); HS = [int(x) for x in sys.argv[6].split(',')]
import fq161 as fq125, gdn126s as G, gdn126 as G0, packed98 as P, gdn159 as G9
exec(open('code/par161_common.py').read())
dev = 'cuda'; C = torch.load(cap, map_location='cpu'); R = len(C['layers']); M = 8
fq125.load_plan(planf)
bits, wt = fq125.S['plan'][j]; L = G0.Lay(bits, wt, dev); bw = torch.tensor(L.bits, device=dev)
lay = [C['layers'][r][j] for r in range(R)]
A_log = lay[0]['A_log'].to(dev); dtb = lay[0]['dt_bias'].to(dev)
S0 = torch.stack([x['S0'] for x in lay]).to(dev).float().contiguous(); H, V, K = S0.shape[1:]
st_ = lambda n: torch.stack([x[n][:TT + 1].reshape(TT + 1, *x[n].shape[1:]) for x in lay], 1).to(dev)
qa, ka, va, aa, ba = st_('q'), st_('k'), st_('v'), st_('a').reshape(TT + 1, R, H), st_('b').reshape(TT + 1, R, H); HK = qa.shape[2]
gg = (-A_log.float().exp() * torch.nn.functional.softplus(aa.float() + dtb.float())).contiguous(); bb = ba.float().sigmoid().contiguous()
import os; per = mkper(os.environ.get('E161_VAR', 'dep'), [c for c, _ in L.xcls]); Xs = torch.empty(R * H, K, V, device=dev)
def run_pk(d, t, chk=False, qq=None, kk_=None, vv_=None):
    o = torch.empty(R * H, V, dtype=torch.bfloat16, device=dev)
    G.step((qq if qq is not None else qa[t]).reshape(R * HK, K).contiguous(), (kk_ if kk_ is not None else ka[t]).reshape(R * HK, K).contiguous(), (vv_ if vv_ is not None else va[t]).reshape(R * H, V).contiguous(), gg[t].reshape(-1), bb[t].reshape(-1), o, L, d, Xs, L.xcls, True, R, H, HK, K, V, M, per=per, chk=chk)
    return o.view(R, H, V)
fq125.S['lay'].clear(); fq125.S['q'].clear()
ssm = torch.zeros(R + 1, H, V, K, device=dev); ssm[1:] = S0; idx = torch.arange(1, R + 1, dtype=torch.int32, device=dev)
fq125.apply_prefill_raw(ssm, idx, j)
d = G9.new_state(L, R, dev); G9.init_state(S0, L, d, FD=1)
for t in range(TT): run_pk(d, t)
t = TT
def scored(dd, dbgmode, qq=None, kk_=None, vv_=None, idxx=idx, sl=slice(None)):
    """one scored step from packed state dd (logical state + queue) -> (o, new logical state [R,H,K,V], dbg dict, queue after)"""
    Rr = dd['codes'].shape[0]
    sm = torch.zeros(Rr + 1, H, V, K, device=dev); sm[1:] = G9.dense_logical(L, dd).transpose(-1, -2)
    fq125.S['q'][j] = tuple(torch.cat([torch.zeros_like(x[:1]), y.clone()], 0) for y, x in zip((dd['qp'], dd['qps'], dd['qv'], dd['qvs']), fq125.S['q'][j]))
    dbg = dict(O=torch.zeros(Rr, H, K, V, device=dev), R=torch.zeros(Rr, H, K, V, device=dev), C=torch.zeros(Rr, H, V, device=dev)); fq125.S['dbg'] = dbgmode
    o = fq125.fused_decode(sm, torch.arange(1, Rr + 1, dtype=torch.int32, device=dev), j, A_log, aa[t][sl], ba[t][sl], dtb, (qq if qq is not None else qa[t])[sl], (kk_ if kk_ is not None else ka[t])[sl], (vv_ if vv_ is not None else va[t])[sl], dbg)[0]
    fq125.S['dbg'] = 0
    return o, sm[1:].transpose(-1, -2).contiguous(), dbg, tuple(x[1:].clone() for x in fq125.S['q'][j])

# --- step 5: how much it matters (layer-level, all heads of the layer) ---
Sin = G9.dense_logical(L, d)
d_s = {n_: v.clone() for n_, v in d.items()}; d_c = {n_: v.clone() for n_, v in d.items()}
o_s, Sout_s, dbgN, _ = scored(d_s, 0)
o_p = run_pk(d_c, t); Sout_p = G9.dense_logical(L, d_c)
def relfro(a, b): return ((a - b).flatten(2).norm(dim=2) / b.flatten(2).norm(dim=2).clamp_min(1e-30))     # [R,H]
res = dict(plan=planf, layer=j, t=t, bits=list(L.bits))
res['packed_vs_scored_state_relfro'] = relfro(Sout_p, Sout_s).cpu().tolist()
res['packed_vs_scored_o_rel'] = ((o_p.float() - o_s.float()).abs().amax(2) / o_s.float().abs().amax(2).clamp_min(1e-30)).cpu().tolist()
res['packed_vs_scored_o_unequal'] = (o_p.float() != o_s.float()).sum(2).cpu().tolist()
# (a) scored batch of 4 vs each item alone (kernel-level batch composition)
bs_state = 0.0; bs_o = 0; bs_tile = 0
for r in range(R):
    dr = {n_: v[r:r + 1].clone() for n_, v in d.items()}
    o1, S1, db1, _ = scored(dr, 0, sl=slice(r, r + 1))
    bs_state = max(bs_state, float((S1[0] - Sout_s[r]).abs().max())); bs_o += int((o1[0].float() != o_s[r].float()).sum()); bs_tile += int((db1['O'][0] != dbgN['O'][r]).sum())
res['scored_batch4_vs_single'] = dict(max_abs_state=bs_state, o_unequal=bs_o, decoded_tile_unequal=bs_tile)
# (b) proxy for upstream batch-composition noise: q, k, v perturbed by one bf16 rounding step (relative U(-2^-8, 2^-8), then bf16)
g = torch.Generator(device=dev); g.manual_seed(7)
def pert(x): return (x.float() * (1 + (torch.rand(x.shape, device=dev, generator=g) * 2 - 1) * 2 ** -8)).to(x.dtype)
qp_, kp_, vp_ = pert(qa[t]), pert(ka[t]), pert(va[t])
o_q, Sout_q, dbgq, _ = scored(d_s, 0, qq=qp_, kk_=kp_, vv_=vp_)
res['scored_perturbed_state_relfro'] = relfro(Sout_q, Sout_s).cpu().tolist()
res['scored_perturbed_o_rel'] = ((o_q.float() - o_s.float()).abs().amax(2) / o_s.float().abs().amax(2).clamp_min(1e-30)).cpu().tolist()
res['scored_perturbed_o_unequal'] = (o_q.float() != o_s.float()).sum(2).cpu().tolist()
json.dump(res, open(outf, 'w'))
import numpy as np
bits = np.array(L.bits)
def stat(a, m): a = np.array(a)[:, m]; return dict(median=float(np.median(a)), p99=float(np.quantile(a, .99)), max=float(a.max()))
for w in sorted(set(L.bits)):
    m = bits == w
    print('width', w, 'heads', int(m.sum()))
    for k in ('packed_vs_scored_state_relfro', 'packed_vs_scored_o_rel', 'scored_perturbed_state_relfro', 'scored_perturbed_o_rel'): print('  ', k, stat(res[k], m))
    print('   o_unequal packed-vs-scored', int(np.array(res['packed_vs_scored_o_unequal'])[:, m].sum()), ' perturbed', int(np.array(res['scored_perturbed_o_unequal'])[:, m].sum()), 'of', int(m.sum()) * R * V)
print('scored batch4 vs single:', res['scored_batch4_vs_single'])
for h in HS: print('head', h, 'bits', L.bits[h], 'packed-vs-scored state relfro', res['packed_vs_scored_state_relfro'][0][h], 'perturbed', res['scored_perturbed_state_relfro'][0][h], 'o rel packed', res['packed_vs_scored_o_rel'][0][h], 'perturbed', res['scored_perturbed_o_rel'][0][h])
