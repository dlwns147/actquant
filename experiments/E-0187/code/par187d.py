"""E-0187 par187d: DIAGNOSTIC for the r10 parity-gate failure (not a gate; par187.py stays frozen).
r10: engine-Q9 vs hook-Q9 state rel median 0.13-0.16 / max 0.23-0.25, pre-commit max 0.017-0.022, while logits KL 3e-4..8e-4. par187 compares two
rows that each run their OWN forward pass, so from the first bf16 / KIVI / codec flip on the two rows' GDN inputs differ (layer-0 state, whose
inputs are the token embedding only, stays at 7.7e-5 / 3.5e-3 while layer 23 reaches 0.18-0.25). The r2/r4 G2 tolerance was measured on a
shadow fed the ARM ROW'S OWN inputs. This script separates the three error sources on the same batch:
  E  engine row (Q9: gdn187k.step7 noq/dyn on the carved queue storage; HX: the deployed gdn126s step), the reference of every comparison;
  P  a second engine row, same arm, no hook                 -> must be bitwise E (row-position independence of the batched forward);
  U  hook row, free inputs (= the r10 gate comparison)      -> trajectory divergence (inputs differ after the first flip);
  T  hook row, GDN inputs (q, k, v, g, beta) TIED to E's at every layer before the kernels -> kernel + codec implementation, accumulated;
  R  hook row, inputs tied AND its state re-synced to E's effective state before every step -> one-step parity (no accumulation).
Hook rows: --arm Q9: hook187 'Q' (p 9, t0 1, init = the stored codes, = par187 Hook2); --arm HX: hook187 'D' p 1 force 1 (= stage-1 Z1: the deployed
kernel step, O' re-encoded through the torch codec at phase TT every step), the incumbent's analogue of hook-Q9 vs engine-Q9.
Per step, GDN layer and comparison: S_rel (Frobenius over heads), S_rel by width class, read o_rel, KL(p_E || p_row); at encodes (Q9: commit
steps; HX: every step) the pre-encode matrix rel (E's CHK scratch vs the matrix the hook handed to its codec) and the code-byte mismatch
fraction by width. Summary per comparison: the frozen par187 criteria evaluated (steps 1-8 max <= 1.5e-3, median <= 1e-3, max <= 0.08,
KL mean <= 2e-3) + the first step / layer where S_rel exceeds 1e-4.
usage: par187d.py --arm Q9|HX --spec gate2.json --hist out/gate_q9.jsonl --out out/diag_q9.json [--steps 64]
(env: env187.sh, E126_LS unset (ls126 slab needed by the Q hook rows), E93_MF >= 5 x prompts)"""
import os, sys, json, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True, choices=['Q9', 'HX']); ap.add_argument('--spec', required=True)
ap.add_argument('--hist', required=True); ap.add_argument('--out', required=True); ap.add_argument('--steps', type=int, default=64)
A = ap.parse_args(); sys.argv = [sys.argv[0]]
import br185
from br185 import B
import torch, numpy as np
import ls126, d170, gdn126s as GS, gdn187k as G7
import hook187 as HK7, hook185 as H5
import state98f as SF
import engine98u as EU, engine98t as ET, engine98i as EI, engine98f as EF
import hyb93b as H, gen98 as G98, lib97
K = V = 128; SP = 8
Q9 = dict(ph=None)
KINDS = ('P', 'U', 'T', 'R')
TIE = []            # (src row, dst row): GDN inputs of dst := src's, every layer, before the kernels
CAP = {}            # (row, layer) -> the matrix the hook handed to its codec at this step
LREC = {}           # per step: (layer) -> dict of per-layer captures


def q9_step(qc, kc, vc, gc, bc, o, L, d, X, cls, l2, m, Hh, Hk, DK, DV, MM, NW=4, chk=False, nw=None, per=None, dm=0, tt=None, sb=None, ly=0, mode=None, msel=-1, **kw):
    return G7.step7(qc, kc, vc, gc, bc, o, L, d, X, cls, l2, m, Hh, Hk, DK, DV, MM, None, 0, 0, 0, noq=1, NW=NW, nw=nw, per=per, chk=chk, qsh=0,
                    mode=mode, msel=msel, dyn=1, ph=Q9['ph'], dm=dm, tt=tt, sb=sb, ly=ly)


def q9_after(j):
    if j == d170.NLAY[0] - 1:
        ph = Q9['ph']; com = ph == SP
        d170.TT.add_(com.to(torch.int32)); ph.copy_(torch.where(com, torch.zeros_like(ph), ph + 1))


class Hook2(HK7.Hook187):           # = par187.Hook2: Q rows start from the stored codes (no boundary re-encode)
    def layer(s, j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run_kernel, te_all):
        for r, c in s.arms.items():
            if c['kind'] == 'Q' and c.get('init') == 'stored' and r in s.live and s.win(r) and (r, j) not in s.st:
                s.st[(r, j)] = dict(cc=int(te_all[r]))
        return super().layer(j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run_kernel, te_all)


def install_q9(hook):
    """= par187.install2, with CHK = 1 on the Q9 launch (scratch X = the matrix the kernel encodes / would encode; bytes-equal by construction)"""
    HK7.install(hook, ls126, d170, GS)
    def step_ls_h(GS_, s_, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
        hook._L[j] = L
        te_all = d170.TT.clone()

        def run():
            mode = d['mode']
            q9_step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode, msel=1, chk=True, **d170.kw(j, d))
            L32, d32 = ls126.lay32(L, d, mode.shape[0])
            GS_.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
            q9_after(j)
        hook.layer(j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run, te_all)
    ls126.step_ls = step_ls_h


def wrap_tie_capture(hook, pairs_all):
    """outer wrapper on ls126.step_ls: tie the GDN inputs (TIE), run the step, capture per-layer read o and E's CHK scratch"""
    f = ls126.step_ls
    orig_reenc = hook.reenc

    def reenc_rec(j, L, d, ro, Xp, te):
        for i, r in enumerate(ro.tolist()): CAP[(int(r), j)] = Xp[i].detach().float().clone()
        return orig_reenc(j, L, d, ro, Xp, te)
    hook.reenc = reenc_rec

    def step_ls_t(GS_, s_, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *rest):
        for src, dst in TIE:
            for t in (qc, kc, vc, gc, bc):
                tv = t.view(m, -1); tv[dst].copy_(tv[src])
        f(GS_, s_, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *rest)
        ov = o.view(m, L.H, V).float(); X = SS[:m].reshape(m, L.H, K, V)
        rec = dict(o={}, X={})
        for e, dst in pairs_all:
            rec['o'][dst] = float((ov[e] - ov[dst]).norm() / ov[e].norm().clamp_min(1e-30))
            if e not in rec['X']: rec['X'][e] = X[e].float().clone()
        LREC[j] = rec
    ls126.step_ls = step_ls_t


def q9_eff(L, d, r, j):
    """= par187.eng_state: checkpoint decoded at phase TT - 1 + the ph pending tuples replayed from the carved storage (fp32)"""
    ia = torch.tensor([r], device=d['codes'].device); tt = d170.TT[[r]] - 1
    x = H5.dec_O(L, d, ia, tt, j)[0]
    cv = G7.carve(d); n = int(Q9['ph'][r]); Hh = L.H; Hk = Hh // 2
    for i in range(n):
        k = H5.l2n(cv['pk'][r, i].reshape(Hk, K).float()).repeat_interleave(2, 0)
        a = cv['pg'][r, i].float().exp(); b = d['qvs'][r, i].view(torch.int16).view(Hh, 2)[:, 1].view(torch.bfloat16).float()
        sc = d['qvs'][r, i].view(torch.int16).view(Hh, 2)[:, 0].view(torch.float16).float()
        v8 = cv['pvc'][r, i].view(torch.float8_e4m3fn).float() * sc[:, None]
        t = torch.einsum('hk,hkv->hv', k, x)
        x = a[:, None, None] * (x - (b[:, None] * k)[:, :, None] * t[:, None, :]) + (b[:, None] * k)[:, :, None] * v8[:, None, :]
    return x


def hx_eff(L, d, r, j):
    """deployed effective state after the step: stored O decoded at phase TT - 1 (the phase just encoded) + the 8 fp8 PW queue terms"""
    ia = torch.tensor([r], device=d['codes'].device)
    x = H5.dec_O(L, d, ia, d170.TT[[r]] - 1, j)[0]
    for i in range(SF.M_PW):
        x = x + SF.fp8_vals(d['qp'][r, i], d['qps'][r, i])[:, :, None] * SF.fp8_vals(d['qv'][r, i], d['qvs'][r, i])[:, None, :]
    return x


def by_width(L, dS, S):
    num = {}; den = {}
    e2t = dS.pow(2).sum((-2, -1)); s2t = S.pow(2).sum((-2, -1)); mh = float((e2t / s2t.clamp_min(1e-30)).sqrt().max())
    e2 = e2t.tolist(); s2 = s2t.tolist()
    for h, (b, co, ao, nb, na) in enumerate(L.heads):
        num[b] = num.get(b, 0.0) + e2[h]; den[b] = den.get(b, 0.0) + s2[h]
    return {str(b): (num[b] / max(den[b], 1e-30)) ** 0.5 for b in sorted(num)}, mh


def code_mismatch(L, d, e, r):
    out = {}
    for h, (b, co, ao, nb, na) in enumerate(L.heads):
        if b >= 16: continue
        n_, m_ = out.get(str(b), (0, 0))
        out[str(b)] = (n_ + int((d['codes'][e, co:co + nb] != d['codes'][r, co:co + nb]).sum()), m_ + nb)
    return {b: n_ / max(m_, 1) for b, (n_, m_) in out.items()}


def main():
    spec = json.load(open(A.spec)); prompts = spec['rows']
    hist = {}
    for l in open(A.hist):
        z = json.loads(l); hist[z['rid']] = z['gen']
    rows = []
    for x in prompts:
        h = hist[x['rid']][:A.steps + 1]
        for kind in ('E',) + KINDS:
            rows.append(dict(x, rid=f"{x['rid']}_{kind}", hist=h, after='forced', t_b=1, n_end=len(h), kind='Q'))
    MF = EF.MF; assert len(rows) <= MF, (len(rows), MF)
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    label, kv_pick, state, entry = G98.resolve('K3P')
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=False)
    Tmax = ((max(len(x['prompt_ids']) + x['n_end'] for x in rows) + 16 + 1023) // 1024) * 1024
    if hasattr(eng.state_store, 'slices'): eng.state_store.slices = []
    out = dict(arm=A.arm, steps=A.steps, prompts=[x['rid'] for x in prompts], per_prompt={})
    with torch.no_grad(), rt.context(), ctx():
        sl = eng.slice_cls(eng, Tmax)
        for j, d in sl.state['S'].items(): d['mode'] = d['mode'].clone()
        its = []; rid2row = {}
        for r, x in enumerate(rows):
            g = torch.Generator().manual_seed(int(x['seed']))
            it = dict(x=x, cap=x['n_end'], gen=g, _gen=[int(x['hist'][0])], next=int(x['hist'][0]), st=[])
            c1, lg = eng.prefill(list(x['prompt_ids'])); sl.join(r, c1, len(x['prompt_ids'])); del c1
            for d in sl.state['S'].values(): d['mode'][r] = 1
            sl.items[r] = it; sl.set_meta(r); its.append(it); rid2row[x['rid']] = r
        Q9['ph'] = torch.zeros(MF, dtype=torch.int32, device=eng.dev)
        TT0 = d170.TT.clone()
        rowof = {(x['rid'], kd): rid2row[f"{x['rid']}_{kd}"] for x in prompts for kd in ('E',) + KINDS}
        hrows = [rowof[(x['rid'], kd)] for x in prompts for kd in ('U', 'T', 'R')]
        for x in prompts:
            for kd in ('T', 'R'): TIE.append((rowof[(x['rid'], 'E')], rowof[(x['rid'], kd)]))
        pairs_all = [(rowof[(x['rid'], 'E')], rowof[(x['rid'], kd)]) for x in prompts for kd in KINDS]
        # decode-start state of every row: queue storage must be empty (frozen convention, as gen187 asserts on the LS=0 path)
        qnz = {f'{j}:{n}': int(d[n][:len(rows)].ne(0).sum()) for j, d in sl.state['S'].items() for n in ('qp', 'qps', 'qv', 'qvs') if bool(d[n][:len(rows)].any())}
        out['queue_nonzero_at_decode_start'] = qnz; out['TT0'] = TT0[:len(rows)].tolist()
        for x in prompts: assert len({int(TT0[rowof[(x['rid'], kd)]]) for kd in ('E',) + KINDS}) == 1, ('par187d: rows of one prompt joined with different TT', x['rid'])
        L0 = eng.state_store.lay[0]
        if A.arm == 'Q9':
            B.apply_actions(eng, sl, [(r, ['stopq']) for r in hrows], rid2row)
            hook = Hook2(NL=len(sl.state['S']), H=L0.H, Hk=int(os.environ.get('E185_HK', '16')), dev=eng.dev)
            for r in hrows: hook.add_arm(r, dict(kind='Q', p=9, t0=1, init='stored'))
            install_q9(hook)
            eff = q9_eff
            def row_state(L, d, r, j, kd): return q9_eff(L, d, r, j) if kd == 'P' else d['f32'][r].float()
        else:
            hook = HK7.Hook187(NL=len(sl.state['S']), H=L0.H, Hk=int(os.environ.get('E185_HK', '16')), dev=eng.dev)
            for r in hrows: hook.add_arm(r, dict(kind='D', p=1, t0=1, force=1))
            HK7.install(hook, ls126, d170, GS)
            eff = hx_eff
            def row_state(L, d, r, j, kd): return hx_eff(L, d, r, j)
        wrap_tie_capture(hook, pairs_all)
        rec = {x['rid']: {kd: dict(S_rel=[], S_w=[], S_maxhead=[], o_rel=[], kl=[], pre_rel={}, code_mm={}) for kd in KINDS} for x in prompts}
        nst = sl.state['S']
        for step in range(1, A.steps + 1):
            # R rows: re-sync to E's effective state before the step (one-step parity)
            for x in prompts:
                e, rr = rowof[(x['rid'], 'E')], rowof[(x['rid'], 'R')]
                for j, d in nst.items():
                    L = eng.state_store.lay[j]
                    if A.arm == 'Q9': d['f32'][rr].copy_(q9_eff(L, d, e, j))
                    else:
                        for n in ('codes', 'aux', 'qp', 'qps', 'qv', 'qvs'): d[n][rr].copy_(d[n][e])
            live = list(range(len(rows)))
            hook.live = set(live); hook.n = {r: len(its[r]['_gen']) for r in live}; hook.pre_step()
            CAP.clear(); LREC.clear()
            toks = torch.full((MF,), eng.pad_id, dtype=torch.long); toks[live] = torch.tensor([its[r]['next'] for r in live], dtype=torch.long)
            lg = eng.step(sl, toks, MF); hook.step_no += 1
            lsm = torch.log_softmax(lg.float().reshape(MF, -1), -1)
            for x in prompts:
                e = rowof[(x['rid'], 'E')]
                SE = {j: eff(eng.state_store.lay[j], d, e, j) for j, d in nst.items()}
                for kd in KINDS:
                    r = rowof[(x['rid'], kd)]; R = rec[x['rid']][kd]
                    pE, pR = lsm[e], lsm[r]; R['kl'].append(float((pE.exp() * (pE - pR)).sum()))
                    sr, sw, smh, orl = [], [], [], []
                    for j, d in nst.items():
                        L = eng.state_store.lay[j]; Sr = row_state(L, d, r, j, kd); dS = Sr - SE[j]
                        sr.append(float(dS.norm() / SE[j].norm().clamp_min(1e-30)))
                        w_, mh = by_width(L, dS, SE[j]); sw.append(w_); smh.append(mh)
                        orl.append(LREC[j]['o'][r] if j in LREC else None)
                        if (r, j) in CAP:
                            Xe = LREC[j]['X'][e]; Xr = CAP[(r, j)]
                            R['pre_rel'].setdefault(str(step), []).append(float((Xe - Xr).norm() / Xr.norm().clamp_min(1e-30)))
                            R['code_mm'].setdefault(str(step), []).append(code_mismatch(L, d, e, r))
                    R['S_rel'].append(sr); R['S_w'].append(sw); R['S_maxhead'].append(smh); R['o_rel'].append(orl)
            for r in live:
                it = its[r]; n = len(it['_gen']); h = it['x']['hist']
                if n < len(h): it['_gen'].append(int(h[n])); it['next'] = int(h[n])
            if step in (1, 2, 3, 8, 9, 10, 18, 27, 36, 45, 54, 63, 64):
                print(f'[par187d] {A.arm} step {step} ph {sorted(set(Q9["ph"][:len(rows)].tolist()))} dTT {sorted(set((d170.TT[:len(rows)] - TT0[:len(rows)]).tolist()))} ' +
                      ' | '.join(f"{x['rid'][:8]} " + ' '.join(f"{kd}:{max(rec[x['rid']][kd]['S_rel'][-1]):.1e}" for kd in KINDS) for x in prompts), flush=True)
    for x in prompts:
        P_ = {}
        for kd in KINDS:
            R = rec[x['rid']][kd]; smax = [max(z) for z in R['S_rel']]
            on = next((i for i, v in enumerate(smax) if v > 1e-4), None)
            crit = dict(pre_commit=max(smax[:8]) <= 1.5e-3, median=float(np.median(smax)) <= 1e-3, max=max(smax) <= 0.08, kl=float(np.mean(R['kl'])) <= 2e-3)
            P_[kd] = dict(R, pre_commit_max=max(smax[:8]), median=float(np.median(smax)), max=max(smax), layer0_max=max(z[0] for z in R['S_rel']),
                          kl_mean=float(np.mean(R['kl'])), onset_step=None if on is None else on + 1,
                          onset_layer=None if on is None else int(np.argmax(R['S_rel'][on])), frozen_criteria=crit, frozen_all=all(crit.values()),
                          pre_rel_max=max((max(v) for v in R['pre_rel'].values()), default=None))
        out['per_prompt'][x['rid']] = P_
    json.dump(out, open(A.out, 'w'))
    for x in prompts:
        for kd in KINDS:
            z = out['per_prompt'][x['rid']][kd]
            print(f"[par187d] {A.arm} {x['rid']} {kd}: pre8 {z['pre_commit_max']:.2e} med {z['median']:.2e} max {z['max']:.2e} L0max {z['layer0_max']:.2e} "
                  f"kl {z['kl_mean']:.2e} onset {z['onset_step']}@L{z['onset_layer']} pre_enc_max {z['pre_rel_max']} frozen {z['frozen_all']}", flush=True)


if __name__ == '__main__': main()
