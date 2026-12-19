"""E-0161 step 1: per-(layer, head, checkpoint) resync mismatch. Copy of parity159 resync with the scored chain dropped (resync needs only the packed chain state).
usage: par161.py cap plan out.pt variant T layers CK"""
import sys, time, torch
pass
import fq159 as fq125, gdn126s as G, gdn126 as G0, packed98 as P, gdn159 as G9
BEST = {4: 2, 6: 4, 8: 2}
DEP = {2: (dict(fq=1, fd=1), 2), 3: (dict(rc=1, wp=1, fq=1, fd=1), 4), 4: (dict(rc=1, wp=1, fq=1, fd=1), 2), 6: (dict(rc=1, wp=1, fq=1, fd=1), 4), 8: (dict(rc=1, wp=1, fq=1, fd=1), 2), 16: ({}, 4), 32: ({}, 4)}
def mkper(var, classes):
    assert var == 'dep'
    per = {}
    for c in classes: z, nw = DEP[c]; z = dict(z); z['nw'] = nw; per[c] = z
    return per
cap, planf, outf, var = sys.argv[1:5]; T = int(sys.argv[5]); LAY = list(range(24)) if sys.argv[6] == 'all' else [int(x) for x in sys.argv[6].split(',')]; CK = int(sys.argv[7])
dev = 'cuda'; C = torch.load(cap, map_location='cpu'); R = len(C['layers']); M = 8
fq125.load_plan(planf)
out = dict(plan=planf, var=var, T=T, CK=CK, items=C['items'], layers={})
t0 = time.time()
for j in LAY:
    bits, wt = fq125.S['plan'][j]; L = G0.Lay(bits, wt, dev); widths = sorted(set(L.bits))
    lay = [C['layers'][r][j] for r in range(R)]
    A_log = lay[0]['A_log'].to(dev); dtb = lay[0]['dt_bias'].to(dev)
    S0 = torch.stack([x['S0'] for x in lay]).to(dev).float().contiguous(); H, V, K = S0.shape[1:]
    st = lambda n: torch.stack([x[n][:T].reshape(T, *x[n].shape[1:]) for x in lay], 1).to(dev)
    qa, ka, va, aa, ba = st('q'), st('k'), st('v'), st('a').reshape(T, R, H), st('b').reshape(T, R, H); HK = qa.shape[2]
    gg = (-A_log.float().exp() * torch.nn.functional.softplus(aa.float() + dtb.float())).contiguous(); bb = ba.float().sigmoid().contiguous()
    dbg2 = dict(O=torch.zeros(R, H, K, V, device=dev), R=torch.zeros(R, H, K, V, device=dev), C=torch.zeros(R, H, V, device=dev))
    Xs = torch.empty(R * H, K, V, device=dev); per = mkper(var, [c for c, _ in L.xcls])
    def run_pk(d, t):
        o = torch.empty(R * H, V, dtype=torch.bfloat16, device=dev)
        G.step(qa[t].reshape(R * HK, K).contiguous(), ka[t].reshape(R * HK, K).contiguous(), va[t].reshape(R * H, V).contiguous(), gg[t].reshape(-1), bb[t].reshape(-1), o, L, d, Xs, L.xcls, True, R, H, HK, K, V, M, per=per, chk=False)
        return o.view(R, H, V)
    fq125.S['lay'].clear(); fq125.S['q'].clear()
    ssm = torch.zeros(R + 1, H, V, K, device=dev); ssm[1:] = S0; idx = torch.arange(1, R + 1, dtype=torch.int32, device=dev)
    fq125.apply_prefill_raw(ssm, idx, j)
    d = G9.new_state(L, R, dev); G9.init_state(S0, L, d, FD=1)
    rec = dict(bits=list(L.bits), steps=[], nz=[], rowf=[], colf=[], neqO=[], stnorm=[], stmax=[], rmin=[], rmax=[], cmin=[], cmax=[], zrow=[], fq_state_neq=[], fq_state_norm=[])
    for t in range(T):
        if t % CK == 0 and t > 0:
            d2 = {n_: v.clone() for n_, v in d.items()}; ssm2 = torch.zeros_like(ssm); ssm2[1:] = G9.dense_logical(L, d).transpose(-1, -2)
            fq125.S['q'][j] = tuple(torch.cat([torch.zeros_like(x[:1]), y.clone()], 0) for x, y in zip(fq125.S['q'][j], (d['qp'], d['qps'], d['qv'], d['qvs'])))
            orr = fq125.fused_decode(ssm2, idx, j, A_log, aa[t], ba[t], dtb, qa[t], ka[t], va[t], dbg2)[0]; opk = run_pk(d2, t)
            Zp, RRp, CCp = G9.dense_parts(L, d2); Op = G9.dense_O(L, d2)
            den = dbg2['R'] * dbg2['C'][:, :, None, :]; Zr = torch.where(den != 0, torch.round(dbg2['O'] / torch.where(den != 0, den, torch.ones_like(den))), torch.zeros_like(den))
            rec['steps'].append(t)
            rec['nz'].append((Zp != Zr).sum((2, 3)).cpu()); rec['rowf'].append((RRp != dbg2['R']).float().amax(-1).sum(2).cpu()); rec['colf'].append((CCp != dbg2['C']).sum(2).cpu())
            rec['neqO'].append((Op != dbg2['O']).sum((2, 3)).cpu())
            lg = ssm2[1:].transpose(-1, -2)    # logical input state [R,H,K,V]
            rec['stnorm'].append(lg.float().norm(dim=(2, 3)).cpu()); rec['stmax'].append(lg.abs().amax((2, 3)).cpu())
            rec['rmin'].append(RRp[..., 0].amin(2).cpu() if False else RRp.amin((2, 3)).cpu()); rec['rmax'].append(RRp.amax((2, 3)).cpu())
            rec['cmin'].append(CCp.amin(2).cpu()); rec['cmax'].append(CCp.amax(2).cpu())
            rec['zrow'].append((Op.abs().amax(3) == 0).sum(2).cpu())
            rec['fq_state_neq'].append(((dbg2['O'] - Op).abs().amax((2, 3))).cpu()); rec['fq_state_norm'].append(dbg2['O'].norm(dim=(2, 3)).cpu())
        opk = run_pk(d, t)
    out['layers'][j] = {k: (torch.stack(v) if k not in ('bits', 'steps') else v) for k, v in rec.items()}
    print(f'layer {j} done {time.time() - t0:.0f}s', flush=True); torch.save(out, outf)
    del qa, ka, va, aa, ba, ssm, d
print('done', time.time() - t0)
