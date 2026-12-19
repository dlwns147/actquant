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
# --- identical input for both sides
Sin = G9.dense_logical(L, d); Ox = G9.dense_O(L, d)                       # logical state (O + queue, fp32) and decoded O
d_s = {n_: v.clone() for n_, v in d.items()}; d_p = {n_: v.clone() for n_, v in d.items()}
o_s, Sout_s, dbg4, q_s = scored(d_s, 4)
o_s0, Sout_s0, dbgN, _ = scored(d_s, 0)
o_p = run_pk(d_p, t, chk=True); om = Xs.view(R, H, K, V).clone()
d_c = {n_: v.clone() for n_, v in d.items()}; o_p2 = run_pk(d_c, t)       # the real (chk off) packed step
res = dict(plan=planf, layer=j, t=t, heads={})
def f64(x): return x.double()
for h in HS:
    b = int(L.bits[h]); out = {}
    for r in range(R):
        e = {}
        k_ = f64(ka[t][r, h // (H // HK)]); q_ = f64(qa[t][r, h // (H // HK)]); k_ = k_ / torch.sqrt((k_ * k_).sum() + 1e-6); q_ = q_ / torch.sqrt((q_ * q_).sum() + 1e-6) * K ** -0.5
        a_ = torch.exp(f64(gg[t][r, h])); be = f64(bb[t][r, h]); v_ = f64(va[t][r, h])
        x64 = f64(Ox[r, h]); Pq = d['qp'][r, :, h].view(torch.float8_e4m3fn).double() * d['qps'][r, :, h].double()[:, None]; Vq = d['qv'][r, :, h].view(torch.float8_e4m3fn).double() * d['qvs'][r, :, h].double()[:, None]
        S64 = x64 + Pq.T @ Vq                                              # exact logical input (fp64 sum of the same decoded pieces)
        e['Smax'] = float(S64.abs().max()); e['Omax'] = float(x64.abs().max()); e['ulp_S'] = float(torch.finfo(torch.float32).eps * S64.abs().max())
        e['Sin_fp32_vs_exact_max'] = float((f64(Sin[r, h]) - S64).abs().max())     # rounding of O + queue into fp32 (what the scored path stores)
        e['O_below_ulp_frac'] = float((x64.abs() < torch.finfo(torch.float32).eps * S64.abs().max() / 2).double().mean())
        # tile reference (fp64): T = a (O - bk (k^T O)) + r0 v0^T, with r0 = fp8 row 0 of Ap = a (P - bk (k.P)) (fp32 as the kernel)
        bk = be * k_; Ap = a_ * (Pq - bk[None, :] * (Pq @ k_)[:, None])
        Apf = Ap.float(); amax = Apf.abs().amax(1); s = amax / 448.0; safe = torch.where(s > 0, s, torch.ones_like(s)); Rc = (Apf / safe[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn); Rv = Rc.double() * torch.where(s > 0, safe, torch.zeros_like(s)).double()[:, None]
        T64 = a_ * (x64 - bk[:, None] * (k_ @ x64)[None, :]) + Rv[0][:, None] * Vq[0][None, :]
        tp = f64(om[r, h]); ts = f64(dbg4['R'][r, h])
        e['tile_unequal_packed_vs_scored'] = int((tp != ts).sum()); e['tile_max_abs_diff'] = float((tp - ts).abs().max())
        e['tile_packed_vs_fp64_max'] = float((tp - T64).abs().max()); e['tile_scored_vs_fp64_max'] = float((ts - T64).abs().max())
        e['tile_packed_vs_fp64_neq_fp32'] = int((tp != T64.float().double()).sum()); e['tile_scored_vs_fp64_neq_fp32'] = int((ts != T64.float().double()).sum())
        e['tile_abs_max_fp64'] = float(T64.abs().max()); e['tile_abs_max_packed'] = float(tp.abs().max()); e['tile_abs_max_scored'] = float(ts.abs().max())
        # tile order of magnitude of the ulp of the logical state a*S
        e['ulp_aS'] = float(torch.finfo(torch.float32).eps * a_ * S64.abs().max())
        # codec equality on the SAME tile: scored tile through the packed whole-tile encoder vs the scored decoded output
        # factors and codes as written
        Zp, RRp, CCp = G9.dense_parts(L, d_c); Op = G9.dense_O(L, d_c)
        e['dec_O_unequal_packed_vs_scored'] = int((Op[r, h] != dbgN['O'][r, h]).sum())
        den = dbgN['R'][r, h] * dbgN['C'][r, h][None, :]; Zr = torch.where(den != 0, torch.round(dbgN['O'][r, h] / torch.where(den != 0, den, torch.ones_like(den))), torch.zeros_like(den))
        e['codes_unequal'] = int((Zp[r, h] != Zr).sum()); e['rowfac_unequal_rows'] = int((RRp[r, h] != dbgN['R'][r, h]).float().amax(-1).sum()); e['colfac_unequal'] = int((CCp[r, h] != dbgN['C'][r, h]).sum())
        e['rowfac_at_fp16_min_packed'] = int((RRp[r, h][:, 0] <= 6e-8).sum()); e['rowfac_at_fp16_min_scored'] = int((dbgN['R'][r, h][:, 0] <= 6e-8).sum())
        e['colfac_at_fp16_min_packed'] = int((CCp[r, h] <= 6e-8).sum()); e['colfac_at_fp16_min_scored'] = int((dbgN['C'][r, h] <= 6e-8).sum())
        # same-tile codec check: scored tile ao -> packed whole-tile encoder (init_state path) vs scored output
        dd_ = G9.new_state(L, R, dev); tmp = torch.zeros(R, H, V, K, device=dev); tmp[r, h] = dbg4['R'][r, h].T; G9.init_state(tmp, L, dd_, FD=1)
        Oini = G9.dense_O(L, dd_)[r, h]; e['codec_same_tile_unequal'] = int((Oini != dbgN['O'][r, h]).sum())
        # logical state out vs fp64 and layer output
        dlog = G9.dense_logical(L, d_c)[r, h]; S1 = a_ * S64; kvv = k_ @ S1; delta = (v_ - kvv) * be; S1n = S1 + k_[:, None] * delta[None, :]
        e['Sout_packed_vs_fp64_max'] = float((f64(dlog) - S1n).abs().max()); e['Sout_scored_vs_fp64_max'] = float((f64(Sout_s0[r, h]) - S1n).abs().max()); e['Sout_packed_vs_scored_max'] = float((dlog - Sout_s0[r, h]).abs().max()); e['Sout_max'] = float(S1n.abs().max())
        e['Sout_rel_fro_packed_vs_scored'] = float((dlog - Sout_s0[r, h]).norm() / Sout_s0[r, h].norm().clamp_min(1e-30))
        o64 = (S1n * q_[:, None]).sum(0); e['o_unequal_bf16'] = int((o_p2[r, h].float() != o_s0[r, h].float()).sum()); e['o_rel_max'] = float((o_p2[r, h].double() - o_s0[r, h].double()).abs().max() / o64.abs().max())
        e['o_packed_vs_fp64_rel'] = float((o_p2[r, h].double() - o64).abs().max() / o64.abs().max()); e['o_scored_vs_fp64_rel'] = float((o_s0[r, h].double() - o64).abs().max() / o64.abs().max())
        # queue out
        e['queue_unequal_bytes'] = int(sum(int((x[r, :, h] != y[r, :, h]).sum()) for x, y in zip(q_s, (d_c['qp'], d_c['qps'], d_c['qv'], d_c['qvs']))))
        out[r] = e
    res['heads'][h] = dict(bits=b, items=out)
json.dump(res, open(outf, 'w'), indent=1)
for h, v in res['heads'].items():
    print(f'== layer {j} head {h} bits {v["bits"]} t {t}')
    for r, e in v['items'].items():
        print(r, {k: (round(x, 9) if isinstance(x, float) else x) for k, x in e.items()})
