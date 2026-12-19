"""E-0159 p1 step 2: packed state codec (gdn126s _sts, width 3 added) vs the scored codec (fq125 fused decode, E125_FAST=1) on identical real inputs.
Real inputs = cap159.py captures (plain-vLLM decode of MATH items: prompt-end fp32 state + per-step a, b, q, k, v of every GDN layer), T = 2048 decode steps.
Per (plan, layer, variant):
  init   : prompt-end encode, packed (gdn159._ini) vs fq125.apply_prefill_raw: logical state values unequal / total, per width.
  chain  : both run freely for T steps from the same prompt-end state: o (bf16 bits) unequal / total every step; logical state at checkpoints.
  resync : every CK steps the scored side is restarted from the packed logical state + packed queue bytes and both take ONE step on the same inputs:
           o and next logical state compared bitwise (pure one-step arithmetic difference).
Logical state = O + sum_s P_s V_s^T over the 8 queue slots (exactly what fq125 stores). usage: parity159.py <cap.pt> <plan.pt> <out.json> <variants,> [T] [layers,] [CK]"""
import sys, json, time, torch
import fq159 as fq125, gdn126s as G, gdn126 as G0, packed98 as P, gdn159 as G9
cap, planf, outf, vars_ = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(',')
T = int(sys.argv[5]) if len(sys.argv) > 5 else 2048; LAY = [int(x) for x in sys.argv[6].split(',')] if len(sys.argv) > 6 and sys.argv[6] != 'all' else list(range(24)); CK = int(sys.argv[7]) if len(sys.argv) > 7 else 64
dev = 'cuda'; C = torch.load(cap, map_location='cpu'); R = len(C['layers']); M = 8
fq125.load_plan(planf); assert fq125.S['fast'], 'scored path must be FAST=1 (E125_FAST default)'
BEST = {4: 2, 6: 4, 8: 2}
def mkper(var, classes):
    """per-class switches. 'dep' = the deployed E-0126 auto_max table (p3/bench126s_rtx.json) + the new 3-bit class like 6-bit: 2 fqfd nw2, 3 rcwpfqfd nw4, 4 rcwpfqfd nw2, 6 rcwpfqfd nw4, 8 rcwpfqfd nw2, 16 base nw4."""
    DEP = {2: (dict(fq=1, fd=1), 2), 3: (dict(rc=1, wp=1, fq=1, fd=1), 4), 4: (dict(rc=1, wp=1, fq=1, fd=1), 2), 6: (dict(rc=1, wp=1, fq=1, fd=1), 4), 8: (dict(rc=1, wp=1, fq=1, fd=1), 2), 16: ({}, 4), 32: ({}, 4)}
    f = dict(fqfd=dict(fq=1, fd=1), dx=dict(rc=1, wp=1, dx=1, fq=1), nofd=dict(rc=1, wp=1, fq=1), plainnofd=dict(fq=1)).get(var)
    per = {}
    if var.startswith('sp8'):   # repair attempt: single-tile codec (SP) for 3/4/6/8-bit with the scored kernel's 8 warps; 2-bit: block kernel with nw by suffix
        n2 = dict(sp8=8, sp8b=4, sp8c=2, sp8d=1)[var]
        return {c: (dict(sp=1, rc=1, wp=1, fq=1, fd=1, nw=8) if c in (3, 4, 6, 8) else dict(fq=1, fd=1, nw=n2) if c == 2 else dict(nw=4)) for c in classes}
    for c in classes:
        if var in ('dep', 'dep3n2'): z, nw = DEP[c]; z = dict(z); z['nw'] = 2 if (var == 'dep3n2' and c == 3) else nw
        else: z = dict(f); z['nw'] = 4 if c >= 16 else BEST.get(c, 4) if var != 'fqfd' else 4
        if c >= 16 and var not in ('dep', 'dep3n2'): z = dict(nw=4)
        per[c] = z
    return per
CKS = sorted(set([1, 2, 8, 64, 256, 1024, T] + list(range(CK, T + 1, CK))))
def agg():  return dict(neq=0, tot=0, maxrel=0.0, maxabs=0.0)
def add(a, neq, tot, mr, ma): a['neq'] += int(neq); a['tot'] += int(tot); a['maxrel'] = max(a['maxrel'], float(mr)); a['maxabs'] = max(a['maxabs'], float(ma))
def cmp_state(a, b):
    """a, b [R, H, K, V] -> per head: neq [H], maxrel [H], maxabs [H] (a = packed, b = scored reference)."""
    neq = (a != b).sum((0, 2, 3)); dd = (a - b).abs()
    return neq, (dd.amax((2, 3)) / b.abs().amax((2, 3)).clamp_min(1e-30)).amax(0), dd.amax((2, 3)).amax(0)
res = dict(cap=cap, plan=planf, T=T, CK=CK, R=R, items=C['items'], gpu=torch.cuda.get_device_name(), variants=vars_, fast=fq125.S['fast'], fq_nw=fq125.S['nw'], layers=LAY, out={})
t0 = time.time()
for var in vars_:
    O = res['out'].setdefault(var, {})
    def put(kind, w, *a, key=None):
        z = O.setdefault(kind if key is None else f'{kind}@{key}', {}).setdefault(str(w), agg()); add(z, *a)
    nheads = {}
    for j in LAY:
        bits, wt = fq125.S['plan'][j]; L = G0.Lay(bits, wt, dev); bw = torch.tensor(L.bits, device=dev); widths = sorted(set(L.bits))
        for w_ in widths: nheads[w_] = nheads.get(w_, 0) + L.bits.count(w_)
        lay = [C['layers'][r][j] for r in range(R)]
        A_log = lay[0]['A_log'].to(dev); dtb = lay[0]['dt_bias'].to(dev)
        S0 = torch.stack([x['S0'] for x in lay]).to(dev).float().contiguous()
        H, V, K = S0.shape[1:]
        st = lambda n: torch.stack([x[n][:T].reshape(T, *x[n].shape[1:]) for x in lay], 1).to(dev)      # [T, R, ...]
        qa, ka, va, aa, ba = st('q'), st('k'), st('v'), st('a').reshape(T, R, H), st('b').reshape(T, R, H)
        HK = qa.shape[2]
        def run_ref(ssm, idx, t, dbg=None): return fq125.fused_decode(ssm, idx, j, A_log, aa[t], ba[t], dtb, qa[t], ka[t], va[t], dbg)[0]    # [R, H, V]
        gg = (-A_log.float().exp() * torch.nn.functional.softplus(aa.float() + dtb.float())).contiguous(); bb = ba.float().sigmoid().contiguous()
        dbg = dict(O=torch.zeros(R, H, K, V, device=dev), R=torch.zeros(R, H, K, V, device=dev), C=torch.zeros(R, H, V, device=dev)); dbg2 = {k_: torch.zeros_like(v_) for k_, v_ in dbg.items()}
        Xs = torch.empty(R * H, K, V, device=dev); per = mkper(var, [c for c, _ in L.xcls])
        def run_pk(d, t, chk=False):
            o = torch.empty(R * H, V, dtype=torch.bfloat16, device=dev)
            G.step(qa[t].reshape(R * HK, K).contiguous(), ka[t].reshape(R * HK, K).contiguous(), va[t].reshape(R * H, V).contiguous(), gg[t].reshape(-1), bb[t].reshape(-1), o, L, d, Xs, L.xcls, True, R, H, HK, K, V, M, per=per, chk=chk)
            return o.view(R, H, V)
        fq125.S['lay'].clear(); fq125.S['q'].clear()
        ssm = torch.zeros(R + 1, H, V, K, device=dev); ssm[1:] = S0; idx = torch.arange(1, R + 1, dtype=torch.int32, device=dev)
        fq125.apply_prefill_raw(ssm, idx, j)
        d = G9.new_state(L, R, dev); G9.init_state(S0, L, d, FD=1)
        def per_w(kind, pn, pm, pa, key=None, tot_per_head=1):
            for w_ in widths:
                m = bw == w_
                put(kind, w_, pn[m].sum().item(), int(m.sum().item()) * tot_per_head, pm[m].max().item(), pa[m].max().item(), key=key)
        def ref_logical(ssm_): return ssm_[1:].transpose(-1, -2).contiguous()
        def parts_cmp(kind, d_, g_, key=None):
            Zp, RRp, CCp = G9.dense_parts(L, d_); Op = G9.dense_O(L, d_)
            den = g_['R'] * g_['C'][:, :, None, :]; Zr = torch.where(den != 0, torch.round(g_['O'] / torch.where(den != 0, den, torch.ones_like(den))), torch.zeros_like(den))
            nz = (Zp != Zr).sum((0, 2, 3)); nO, mrO, maO = cmp_state(Op, g_['O'])
            rrs = slice(None); nrr_all = (RRp != g_['R']).float()
            nrr = (nrr_all[..., ::1].amax(-1)).sum((0, 2)) if True else None    # row-factor entries unequal (a row counts once; 2-bit: any of its 4 group factors)
            nc = (CCp != g_['C']).sum((0, 2))
            for w_ in widths:
                if w_ >= 16: continue
                m = bw == w_; ne = int(m.sum().item()); tv = ne * R * K * V
                put(kind + '_O', w_, nO[m].sum().item(), tv, mrO[m].max().item(), maO[m].max().item(), key=key)
                put(kind + '_codes', w_, nz[m].sum().item(), tv, 0, 0, key=key)
                put(kind + '_rowfactor', w_, nrr[m].sum().item(), ne * R * K, 0, 0, key=key)
                put(kind + '_colfactor', w_, nc[m].sum().item(), ne * R * V, 0, 0, key=key)
        n, mr, ma = cmp_state(G9.dense_logical(L, d), ref_logical(ssm)); per_w('init_state', n, mr, ma, tot_per_head=R * K * V)
        qb = fq125.S['q'][j]; qn = sum(int((x[1:] != y).sum()) for x, y in zip(qb, (d['qp'], d['qps'], d['qv'], d['qvs'])))
        O.setdefault('init_queue_unequal', 0); O['init_queue_unequal'] += qn
        neq_o = torch.zeros(H, dtype=torch.int64, device=dev); mr_o = torch.zeros(H, device=dev); ma_o = torch.zeros(H, device=dev)
        for t in range(T):
            # ---- resync one-step test at checkpoints (step t uses the state after t steps)
            if t % CK == 0 and t > 0:
                d2 = {n_: v.clone() for n_, v in d.items()}; ssm2 = torch.zeros_like(ssm); ssm2[1:] = G9.dense_logical(L, d).transpose(-1, -2)
                fq125.S['q'][j] = tuple(torch.cat([torch.zeros_like(x[:1]), y.clone()], 0) for x, y in zip(fq125.S['q'][j], (d['qp'], d['qps'], d['qv'], d['qvs'])))
                qkeep = None
                orr = run_ref(ssm2, idx, t, dbg2); opk = run_pk(d2, t)
                dn = (opk.float() != orr.float()).sum((0, 2)); dd = (opk.float() - orr.float()).abs()
                per_w('resync_o', dn, dd.amax(2).amax(0) / orr.float().abs().amax(2).amax(0).clamp_min(1e-30), dd.amax(2).amax(0), tot_per_head=R * V)
                n, mr, ma = cmp_state(G9.dense_logical(L, d2), ref_logical(ssm2)); per_w('resync_state', n, mr, ma, tot_per_head=R * K * V); parts_cmp('resync', d2, dbg2)
                qn = sum(int((x[1:] != y).sum()) for x, y in zip(fq125.S['q'][j], (d2['qp'], d2['qps'], d2['qv'], d2['qvs']))); O.setdefault('resync_queue_unequal', 0); O['resync_queue_unequal'] += qn
                # ---- codec on the SAME tile: packed kernel's own pre-encode tile om (CHK scratch) from the same start state, encoded by the scored codec (fq125 MODE 0 = GGA of a dense tile)
                d3 = {n_: v.clone() for n_, v in d.items()}; run_pk(d3, t, chk=True)
                ssm3 = torch.zeros_like(ssm); ssm3[1:] = Xs.view(R, H, K, V).transpose(-1, -2); ssm3_in = ssm3[1:].clone()
                for b_ in (16, 32): pass
                fq125.S['q'][j] = tuple(torch.zeros_like(x) for x in fq125.S['q'][j])
                fq125.apply_prefill_raw(ssm3, idx, j)
                n, mr, ma = cmp_state(G9.dense_O(L, d3), ref_logical(ssm3)); per_w('tile_codec', n, mr, ma, tot_per_head=R * K * V)
                d4 = G9.new_state(L, R, dev); S3 = ssm3_in.clone(); G9.init_state(S3, L, d4, FD=1)       # same tile through the whole-tile packed encoder (gdn159._ini)
                n, mr, ma = cmp_state(G9.dense_O(L, d4), ref_logical(ssm3)); per_w('tile_ini', n, mr, ma, tot_per_head=R * K * V)
                fq125.S['q'][j] = qb      # restore main-chain queue (qb = same tensors object tuple: see below)
            # ---- main free-running chain
            orr = run_ref(ssm, idx, t, dbg); opk = run_pk(d, t); qb = fq125.S['q'][j]
            neq_o += (opk.float() != orr.float()).sum((0, 2)); dd = (opk.float() - orr.float()).abs()
            mr_o = torch.maximum(mr_o, dd.amax(2).amax(0) / orr.float().abs().amax(2).amax(0).clamp_min(1e-30)); ma_o = torch.maximum(ma_o, dd.amax(2).amax(0))
            if (t + 1) in CKS:
                n, mr, ma = cmp_state(G9.dense_logical(L, d), ref_logical(ssm)); per_w('chain_state', n, mr, ma, key=t + 1, tot_per_head=R * K * V); parts_cmp('chain', d, dbg, key=t + 1)
        per_w('chain_o', neq_o, mr_o, ma_o, tot_per_head=R * V * T)
        print(f'[{var}] layer {j} done {time.time() - t0:.0f}s', flush=True)
        del qa, ka, va, aa, ba, ssm, d
    O['heads_per_width'] = nheads
    json.dump(res, open(outf, 'w'), indent=1)
res['sec'] = time.time() - t0; json.dump(res, open(outf, 'w'), indent=1); print('done', outf, res['sec'])
