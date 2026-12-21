"""E-0187 hook187: deferred-commit arms inside the br184q quad engine (eager; installed in place of ls126.step_ls).

Deployed step (codeq/gdn126s._sts, E-0185 17:52 notes): decode stored O (2-bit: subtractive quad decode, phase TT - 1), S = O + 8 fp8 PW
terms, read o = (A S + beta k v^T)^T q (queue key factors re-rounded to fp8 after A), then O' = A_t O + r0 v0^T (the oldest queue entry rolls
into the matrix), encode O' (phase TT); queue shifts once (new entry fp8(beta k), fp8(v)); TT += 1 per row per step.

Arm 'D' (PW queue KEPT; cfg p, t0): the matrix is re-quantised only at commits (window write i = n - t0, commit iff (i + 1) % p == 0).
  Between commits the stored codes stay the checkpoint O_c (codes / aux restored after the kernel; TT restored by the driver, so the kernel
  keeps decoding O_c with its own phase), and the exact matrix O_t = A_t O_{t-1} + r0_t v0_t^T is carried as D_t = O_t - dec(O_c) in fp32:
    read:  o_t += (A_t D_{t-1})^T q_t        (the kernel read is linear in the matrix; = hook185's channel)
    write: O_t = X_t + A_t D_{t-1}           (X_t = the kernel's own O' from dec(O_c), CHK scratch; includes r0_t v0_t^T exactly)
    commit: encode O_t with the engine codec (hook185 reenc = statecodecs.fit_codes as patched by d170, phase te = TT), D = 0.
  The queue advances exactly once per logical write (the kernel's own shift, untouched). D is identically 0 at p = 1, so no reenc runs and
  the row IS the deployed row (gate G1: bitwise). cfg force=1 re-encodes every commit through reenc even when D = 0 (row Z1: codec-path
  control, = E-0185 FBZ).
  This is a simulation of the replay buffer: D stands for the p - 1 stored (k, g, beta, rolled-out queue entry) tuples replayed at read
  (identical in exact arithmetic; fp32 rounding order differs).
Arm 'Q' (PW queue RE-PURPOSED as the pending buffer; cfg p): the row runs in mode 0 (ls126 f32 slab, exact GDN arithmetic, no queue) from t0
  (driver action stopq@all at t_b: f32 := deployed effective state, queue zeroed). After each kernel write:
    non-commit: the write's value is the stored fp8 one: S += beta k (v8 - v)^T, v8 = fp8(v) with fp16 scale (264 B slot); the read of
                this step used the exact v (as the deployed path reads the current write exactly)
    commit:     S := dec(Q(S)) (reenc into the row's unused codes + dec_O, phase = own commit counter starting at TT(t0), consecutive)
Per-head instrumentation (ideas i1 decision; law fitting later): rows with cfg ex=<EX slot>: per (layer, head) sums over sampled window
  steps of ||(S_row - S_EX)^T q_row||^2 (read error vs the in-batch exact state, after this step's write) and ||S_row - S_EX||_F^2, and at
  commits the residual energy ||dec(Q(O)) - O||^2 (R0 / Z1: every write; D / Q: commit writes).
Reference shadow (cfg ref=1, gate G2): an independent torch replay of the deployed recurrence that skips only the intermediate matrix
  quantisations (own fp8 queue arithmetic, own O_ref, commits quantised through the same codec into a spare row), compared per step with
  the arm row: queue bytes, effective matrix, read output."""
import os, torch
import hook185 as H5

K = V = 128
SST = int(os.environ.get('E187_SST', '1'))      # per-head stats every SST window steps


import triton, triton.language as tl


@triton.jit
def _cast8(X, Y, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); mk = i < N
    tl.store(Y + i, tl.load(X + i, mask=mk, other=0.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True), mask=mk)


def tl_fp8(y):
    """the kernel's own fp32 -> e4m3 cast (Triton .to(float8e4nv)); torch's cast differs at rounding ties (smoke 12-22: 0.4 % of queue codes)"""
    y = y.contiguous().float(); out = torch.empty(y.shape, dtype=torch.uint8, device=y.device); n = y.numel()
    _cast8[(triton.cdiv(n, 1024),)](y, out, n, BLOCK=1024)
    return out.view(torch.float8_e4m3fn)


def fp8_rows(x, scale_dtype=torch.float32):
    """gdn98k._fp8 along the last axis: amax / 448 scale (optionally rounded to fp16 first), IEEE division, the kernel's cast -> (codes e4m3, scale)"""
    amax = x.abs().amax(-1); s = amax / 448.0
    if scale_dtype != torch.float32: s = s.to(scale_dtype).float()
    safe = torch.where(s > 0, s, torch.ones_like(s))
    c = tl_fp8((x / safe[..., None]).clamp(-448.0, 448.0))
    return c, torch.where(s > 0, safe, torch.zeros_like(safe))


def fp8_val(c, s): return c.float() * s[..., None]


class Hook187:
    def __init__(s, NL, H, Hk, dev, spare=None):
        s.NL, s.H, s.Hk, s.REP, s.dev = NL, H, Hk, H // Hk, dev
        s.arms = {}; s.n = {}; s.live = set(); s.step_no = 0; s._L = {}; s.spare = spare
        s.st = {}            # (slot, j) -> per row-layer state
        s.stat = {}          # slot -> dict of [NL, H] float64 accumulators
        s.ref = {}           # (slot, j) -> reference shadow
        s.refrep = {}        # slot -> list of per-step comparison dicts
        s.tt_restore = set(); s.tup = {}

    def add_arm(s, slot, cfg):
        s.arms[slot] = dict(cfg)
        if cfg.get('ex') is not None:
            z = lambda: torch.zeros(s.NL, s.H, dtype=torch.float64, device=s.dev)
            s.stat[slot] = dict(rerr=z(), ferr=z(), nst=z(), e2c=z(), nc=z(), e2init=z())

    def win(s, r):
        c = s.arms[r]; return c['t0'] <= s.n[r] < c['t0'] + c.get('nw', 10 ** 9)

    def commit(s, r):
        c = s.arms[r]; return (s.n[r] - c['t0'] + 1) % c['p'] == 0

    def pre_step(s):
        """called by the driver before eng.step: rows whose TT must be restored after this step"""
        s.tt_restore = {r for r, c in s.arms.items() if c['kind'] == 'D' and r in s.live and s.win(r) and not s.commit(r)}

    # ------------------------------------------------------------------ per GDN layer
    def layer(s, j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run_kernel, te_all):
        Hh, Hk, REP = s.H, s.Hk, s.REP
        if not getattr(s, '_dt', False): s._dt = True; print(f'[hook187] input dtypes q {qc.dtype} k {kc.dtype} v {vc.dtype} g {gc.dtype} beta {bc.dtype}', flush=True)
        act = [r for r in s.arms if s.arms[r]['kind'] in ('D', 'Q') and r in s.live and s.win(r)]
        exl = [r for r in act if s.arms[r].get('ex') is not None]
        if not act: return run_kernel()
        q = qc.view(m, Hk, K).float(); k = kc.view(m, Hk, K).float()
        if l2: q = H5.l2n(q); k = H5.l2n(k)
        q = q * (K ** -0.5)
        qr, kr = q.repeat_interleave(REP, 1), k.repeat_interleave(REP, 1)
        a = gc.view(m, Hh).float().exp(); be = bc.view(m, Hh).float(); v = vc.view(m, Hh, V).float()
        L = s._L[j]
        saved = {}
        for r in act:
            c = s.arms[r]
            if c['kind'] == 'D' and not s.commit(r): saved[r] = (d['codes'][r].clone(), d['aux'][r].clone())
            if c['kind'] == 'D' and (r, j) not in s.st:      # window start: checkpoint = the stored codes, encoded with phase TT - 1
                s.st[(r, j)] = dict(D=None, tec=int(te_all[r]) - 1, decC=H5.dec_O(L, d, torch.tensor([r], device=s.dev), te_all[[r]] - 1, j)[0])
            if c['kind'] == 'Q' and (r, j) not in s.st:
                # review v2 (1): the queue bytes become the pending buffer, so the boundary state (stopq: deployed O + 8 PW terms) must itself be a
                # stored checkpoint: encode it once with the deployed codec at phase TT (its error is charged), then commits continue at TT + 1, ...
                ia0 = torch.tensor([r], device=s.dev); cc = torch.tensor([int(te_all[r])], device=s.dev, dtype=te_all.dtype); x0 = d['f32'][r].clone()
                s.reenc(j, L, d, ia0, x0[None], cc); dq = H5.dec_O(L, d, ia0, cc, j)[0]; d['f32'][r].copy_(dq)
                s.st[(r, j)] = dict(cc=int(te_all[r]) + 1)
                if r in s.stat: s.stat[r]['e2init'][j] += (dq - x0).pow(2).sum((-2, -1)).double()
            if c.get('ref') and (r, j) not in s.ref and s.n[r] == c['t0']: s._ref_init(r, j, d, te_all)
        run_kernel()
        X = SS[:m].reshape(m, Hh, K, V); ov = o.view(m, Hh, V)
        for r in act:
            c = s.arms[r]; ia = torch.tensor([r], device=s.dev); stt = s.st.get((r, j)); com = s.commit(r)
            E2 = None
            if c['kind'] == 'D':
                Dp = stt['D']
                AD = H5.apply_A(Dp[None], kr[[r]], a[[r]], be[[r]])[0] if Dp is not None else None
                if AD is not None: ov[r] = (ov[r].float() + H5.read_out(AD[None], qr[[r]])[0]).to(ov.dtype)
                Oex = X[r] + AD if AD is not None else X[r].clone()
                if com:
                    if AD is not None or c.get('force'):
                        s.reenc(j, L, d, ia, Oex[None], te_all[[r]])
                    newdec = H5.dec_O(L, d, ia, te_all[[r]], j)[0]
                    E2 = (newdec - Oex).pow(2).sum((-2, -1))
                    stt['D'] = None; stt['decC'] = newdec; stt['tec'] = int(te_all[r]); Seff_mat = newdec
                else:
                    cd, ca = saved[r]; d['codes'][r].copy_(cd); d['aux'][r].copy_(ca)
                    stt['D'] = Oex - stt['decC']; Seff_mat = Oex
                if (r in exl and (s.n[r] - c['t0']) % SST == 0 and s.n[r] >= c.get('s0', c['t0'])) or c.get('ref'):
                    Seff = Seff_mat + s._queue_terms(d, r)
            else:   # 'Q'
                f = d['f32']
                assert int(d['mode'][r]) == 0, ('E-0187: Q row must be in mode 0', r, j)
                if com:
                    pre = f[r].clone(); s.reenc(j, L, d, ia, pre[None], torch.tensor([stt['cc']], device=s.dev, dtype=te_all.dtype))
                    newdec = H5.dec_O(L, d, ia, torch.tensor([stt['cc']], device=s.dev, dtype=te_all.dtype), j)[0]
                    E2 = (newdec - pre).pow(2).sum((-2, -1)); f[r].copy_(newdec); stt['cc'] += 1
                else:
                    c8, s8 = fp8_rows(v[r], torch.float16); dv = fp8_val(c8, s8) - v[r]
                    f[r].add_(be[r][:, None, None] * kr[r][:, :, None] * dv[:, None, :])
                Seff = f[r]; Seff_mat = f[r]
            if r in s.stat:
                st_ = s.stat[r]
                if E2 is not None and s.n[r] >= c.get('s0', c['t0']): st_['e2c'][j] += E2.double(); st_['nc'][j] += 1
                if (s.n[r] - c['t0']) % SST == 0 and s.n[r] >= c.get('s0', c['t0']):
                    ex = c['ex']; err = Seff - d['f32'][ex]
                    st_['rerr'][j] += torch.einsum('hk,hkv->hv', qr[r], err).pow(2).sum(-1).double()
                    st_['ferr'][j] += err.pow(2).sum((-2, -1)).double(); st_['nst'][j] += 1
            if c.get('ref'): s._ref_step(r, j, d, q, k, v, a, be, ov, Seff, te_all, com, Seff_mat, stt['tec'] if c['kind'] == 'D' else stt['cc'] - 1)

    def _queue_terms(s, d, r):
        import state98f as SF
        out = torch.zeros(s.H, K, V, device=s.dev)
        for i in range(SF.M_PW):
            p = SF.fp8_vals(d['qp'][r, i], d['qps'][r, i]); vv = SF.fp8_vals(d['qv'][r, i], d['qvs'][r, i])
            out += p[:, :, None] * vv[:, None, :]
        return out

    # ------------------------------------------------------------------ stats-only rows (R0: deployed path, every write is a commit)
    def layer_plain(s, j, d, q, te_all, X, rows):
        L = s._L[j]
        for r in rows:
            c = s.arms[r]
            if not s.win(r): continue
            ia = torch.tensor([r], device=s.dev); newdec = H5.dec_O(L, d, ia, te_all[[r]], j)[0]
            st_ = s.stat[r]; st_['e2c'][j] += (newdec - X[r]).pow(2).sum((-2, -1)).double(); st_['nc'][j] += 1
            if (s.n[r] - c['t0']) % SST == 0:
                err = newdec + s._queue_terms(d, r) - d['f32'][c['ex']]
                st_['rerr'][j] += torch.einsum('hk,hkv->hv', q[r], err).pow(2).sum(-1).double()
                st_['ferr'][j] += err.pow(2).sum((-2, -1)).double(); st_['nst'][j] += 1

    # ------------------------------------------------------------------ reference shadow (gate G2)
    def _ref_init(s, r, j, d, te_all):
        L = s._L[j]; ia = torch.tensor([r], device=s.dev); c = s.arms[r]
        if c['kind'] == 'D':
            s.ref[(r, j)] = dict(O=H5.dec_O(L, d, ia, te_all[[r]] - 1, j)[0], qp=d['qp'][r].clone(), qps=d['qps'][r].clone(), qv=d['qv'][r].clone(),
                                 qvs=d['qvs'][r].clone(), cc=int(te_all[r]))
        else:
            s.ref[(r, j)] = dict(O=d['f32'][r].clone(), cc=int(te_all[r]) + 1)

    def _ref_quant(s, j, d, x, te):
        sp = torch.tensor([s.spare], device=s.dev); tt = torch.tensor([te], device=s.dev, dtype=torch.int32)
        s.reenc(j, s._L[j], d, sp, x[None], tt)
        return H5.dec_O(s._L[j], d, sp, tt, j)[0]

    def _ref_step(s, r, j, d, q, k, v, a, be, ov, Seff, te_all, com, mat, ckph):
        """independent replay of one write; compares with the arm row (Seff = the arm's effective state after the write, o = its read)"""
        R = s.ref[(r, j)]; c = s.arms[r]; REP = s.REP
        qh = q[r].repeat_interleave(REP, 0); kh = k[r].repeat_interleave(REP, 0); vh = v[r]; ar = a[r]; br = be[r]
        out = dict(step=s.n[r], j=j, commit=bool(com))
        if c['kind'] == 'D':
            P = R['qp'].view(torch.float8_e4m3fn).float() * R['qps'][..., None]          # [M, H, K]
            Vq = R['qv'].view(torch.float8_e4m3fn).float() * R['qvs'][..., None]         # [M, H, V]
            bk = br[:, None] * kh
            Ap = ar[None, :, None] * (P - bk[None] * (kh[None] * P).sum(-1, keepdim=True))
            Rc, Rs = fp8_rows(Ap); Rv = fp8_val(Rc, Rs)
            S = R['O'] + torch.einsum('mhk,mhv->hkv', P, Vq)
            kS = torch.einsum('hk,hkv->hv', kh, S)
            delta = (vh - ar[:, None] * kS) * br[:, None]
            st = ar[:, None, None] * S + kh[:, :, None] * delta[:, None, :]
            o_ref = torch.einsum('hk,hkv->hv', qh, st).to(torch.bfloat16).float() + torch.einsum('mh,mhv->hv', ((Rv - Ap) * qh[None]).sum(-1), Vq)
            om = ar[:, None, None] * (R['O'] - bk[:, :, None] * torch.einsum('hk,hkv->hv', kh, R['O'])[:, None, :]) + Rv[0][:, :, None] * Vq[0][:, None, :]
            R['O'] = s._ref_quant(j, d, om, int(te_all[r])) if com else om
            tup = (kh, ar, br, Rv[0], Vq[0])
            pc, ps = fp8_rows(bk); vc8, vs = fp8_rows(vh)
            R['qp'] = torch.cat([Rc[1:].view(torch.uint8), pc.view(torch.uint8)[None]]); R['qps'] = torch.cat([Rs[1:], ps[None]])
            R['qv'] = torch.cat([R['qv'][1:], vc8.view(torch.uint8)[None]]); R['qvs'] = torch.cat([R['qvs'][1:], vs[None]])
            out['queue_bytes_differ'] = int((R['qp'] != d['qp'][r]).sum() + (R['qv'] != d['qv'][r]).sum()) + int((R['qps'] != d['qps'][r]).sum() + (R['qvs'] != d['qvs'][r]).sum())
            Sref = R['O'] + torch.einsum('mhk,mhv->hkv', R['qp'].view(torch.float8_e4m3fn).float() * R['qps'][..., None], R['qv'].view(torch.float8_e4m3fn).float() * R['qvs'][..., None])
            out['o_rel'] = float((ov[r].float() - o_ref).norm() / o_ref.norm().clamp_min(1e-30))
        else:
            O = R['O']; kO = torch.einsum('hk,hkv->hv', kh, O)
            if com:
                st = ar[:, None, None] * O + kh[:, :, None] * ((vh - ar[:, None] * kO) * br[:, None])[:, None, :]
                R['O'] = s._ref_quant(j, d, st, R['cc']); R['cc'] += 1
            else:
                c8, s8 = fp8_rows(vh, torch.float16); v8 = fp8_val(c8, s8); tup = (kh, ar, br, br[:, None] * kh, v8)
                R['O'] = ar[:, None, None] * (O - br[:, None, None] * kh[:, :, None] * kO[:, None, :]) + br[:, None, None] * kh[:, :, None] * v8[:, None, :]
            Sref = R['O']
        out['S_rel'] = float((Seff - Sref).norm() / Sref.norm().clamp_min(1e-30))
        # review v2 (1): reconstruction from what a packed layout would hold: the stored checkpoint codes (decoded at their own phase) + the
        # pending tuples (k, a, beta, key factor, value), replayed in order; must equal the arm's matrix state
        TP = s.tup.setdefault((r, j), [])
        if com: TP.clear()
        else: TP.append(tup)
        x = H5.dec_O(s._L[j], d, torch.tensor([r], device=s.dev), torch.tensor([ckph], device=s.dev, dtype=torch.int32), j)[0]
        for (k_, a_, b_, r_, v_) in TP:
            x = a_[:, None, None] * (x - b_[:, None, None] * k_[:, :, None] * torch.einsum('hk,hkv->hv', k_, x)[:, None, :]) + r_[:, :, None] * v_[:, None, :]
        out['recon_rel'] = float((x - mat).norm() / mat.norm().clamp_min(1e-30)); out['npend'] = len(TP)
        out['S_rel_maxhead'] = float(((Seff - Sref).pow(2).sum((-2, -1)) / Sref.pow(2).sum((-2, -1)).clamp_min(1e-30)).sqrt().max())
        s.refrep.setdefault(r, []).append(out)

    def results(s):
        return {str(r): {k_: v_.cpu().numpy() for k_, v_ in st.items()} for r, st in s.stat.items()}


HOOK = None


def install(hook, ls126, d170, GS):
    """ls126.step_ls -> br184q quad step with CHK = 1 on the S-plan launch (scratch X = O' per head) + hook187; eager only."""
    global HOOK
    HOOK = hook

    def step_ls_h(GS_, s_, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
        hook._L[j] = L
        te_all = d170.TT.clone()

        def run():
            mode = d['mode']
            GS_.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode, msel=1, chk=True, **d170.kw(j, d))
            L32, d32 = ls126.lay32(L, d, mode.shape[0])
            GS_.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
            d170.after(j)
        plain = [r for r, c in hook.arms.items() if c['kind'] == 'R' and r in hook.live]
        hook.layer(j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run, te_all) if any(c['kind'] != 'R' for c in hook.arms.values()) else run()
        if plain:
            q = qc.view(m, Hk, K).float()
            if l2: q = H5.l2n(q)
            q = (q * (K ** -0.5)).repeat_interleave(hook.REP, 1)
            hook.layer_plain(j, d, q, te_all, SS[:m].reshape(m, Hh, K, V), plain)

    ls126.step_ls = step_ls_h

    @torch.no_grad()
    def reenc(j, L, d, ro, Xp, te):
        """= hook185 reenc: engine codec re-encode (statecodecs.fit_codes as patched by d170, phase te per row; packed98 packing)"""
        import statecodecs as C, packed98 as P, pre126 as PR
        bits = torch.tensor(list(L.bits), dtype=torch.int32, device=Xp.device); w = L.w.to(Xp.device)
        for t in sorted(set(te.tolist())):
            sel = (te == t).nonzero()[:, 0]; g = ro[sel]; x = Xp[sel]; R = g.numel()
            d170.CUR['layer'] = j; d170.CUR['t'] = int(t)
            _, z, r_full, c, _i = C.fit_codes(x, bits, w, H5.GROUP, None)
            for b, (hs, cidx, aidx) in PR._plan(L, x.device).items():
                n = hs.numel()
                if b == 32: d['aux'][g[:, None, None], aidx[None]] = x[:, hs].float().contiguous().view(torch.float16).reshape(R, n, -1); continue
                if b == 16: d['aux'][g[:, None, None], aidx[None]] = x[:, hs].half().reshape(R, n, -1); continue
                zz = z[:, hs]; off = (zz + 3) / 2 if b == 2 else zz + (2 ** (b - 1) - 1)
                d['codes'][g[:, None, None], cidx[None]] = P.pack_codes(off.reshape(R * n, *off.shape[2:]), b).reshape(R, n, -1)
                rr = r_full[:, hs][..., ::32] if b == 2 else r_full[:, hs][..., :1]
                d['aux'][g[:, None, None], aidx[None]] = torch.cat([rr.half().reshape(R, n, -1), c[:, hs].half().reshape(R, n, -1)], 2)
    hook.reenc = reenc
