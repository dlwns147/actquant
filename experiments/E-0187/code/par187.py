"""E-0187 stage-2 parity gate: engine-Q9 (packed kernel gdn187k.step7 noq / dyn on the carved queue storage, as gen187 runs it) vs hook-Q9
(hook187 'Q' arm: mode-0 fp32 slab, exact GDN step, non-commit S += beta k (v8 - v)^T, commit S := dec(Q(S)) through the engine codec) on the same
prompts, both rows forced along the same tokens (the gen187 Q9 run's own generation), eager, one process.
Decode-start convention (frozen, = gen187): checkpoint = the stored prompt-end codes (phase TT - 1); hook row: stopq at the first decode write
(f32 = exact decode of those codes, queue empty), cfg init='stored' (no boundary re-encode), commits at phase TT, TT + 1, ...; both commit at
decode writes 9, 18, ... Per step and GDN layer: S_rel = ||S_engine - S_hook||_F / ||S_hook||_F (S_engine = dec(stored codes, phase TT - 1) +
replay of the ph pending tuples read back from the carved storage), per step KL(p_hook || p_engine), |d log p(forced token)|; and the eager
engine-row logits vs gen187's graph-mode dump (identity check).
GATE (frozen before any output; review v3: 'state error + logits within the r2 G2 tolerance'): per prompt
  (1) steps 1-8 (before the first commit): max over layers S_rel <= 1.5e-3 (r4 G2 noise floor; r2/r4 measured Q9 1.7e-7);
  (2) all 64 steps: median of the per-step max-layer S_rel <= 1e-3 and max <= 0.08 (r2: Q9 median 1.5e-5, max 2e-2 at commits; r4 ceiling 0.08);
  (3) mean per-step KL(p_hook || p_engine) <= 2e-3 nats (the stage-1 Z1 codec-path validity bound).
The pre-fix kernel's signature (commit drops beta k v^T of every head at writes 9, 18, ...) is an O(1e-2 .. 1e-1) state error per commit on
every layer, far above (2).
usage: par187.py --spec gate.json --hist out/gate_q9.jsonl --cmp out/gate_q9.lsm.pt --out out/gate_par.json --steps 64
(env: env187.sh, E126_LS unset (ls126 on, needed by the hook rows), E93_MF >= 2 x prompts)"""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--spec', required=True); ap.add_argument('--hist', required=True); ap.add_argument('--cmp', default='')
ap.add_argument('--out', required=True); ap.add_argument('--steps', type=int, default=64)
A = ap.parse_args(); sys.argv = [sys.argv[0]]
import br185
from br185 import B
import torch, numpy as np
import ls126, d170, gdn126s as GS, gdn187k as G7
import hook187 as HK7, hook185 as H5
import engine98u as EU, engine98t as ET, engine98i as EI, engine98f as EF
import hyb93b as H, gen98 as G98, lib97, mathscore as M
K = V = 128; SP = 8
Q9 = dict(ph=None)


def q9_step(qc, kc, vc, gc, bc, o, L, d, X, cls, l2, m, Hh, Hk, DK, DV, MM, NW=4, chk=False, nw=None, per=None, dm=0, tt=None, sb=None, ly=0, mode=None, msel=-1, **kw):
    return G7.step7(qc, kc, vc, gc, bc, o, L, d, X, cls, l2, m, Hh, Hk, DK, DV, MM, None, 0, 0, 0, noq=1, NW=NW, nw=nw, per=per, chk=chk, qsh=0,
                    mode=mode, msel=msel, dyn=1, ph=Q9['ph'], dm=dm, tt=tt, sb=sb, ly=ly)


def q9_after(j):
    if j == d170.NLAY[0] - 1:
        ph = Q9['ph']; com = ph == SP
        d170.TT.add_(com.to(torch.int32)); ph.copy_(torch.where(com, torch.zeros_like(ph), ph + 1))


class Hook2(HK7.Hook187):
    def layer(s, j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run_kernel, te_all):
        for r, c in s.arms.items():      # decode-start checkpoint = the stored codes: no boundary re-encode (hook187 would re-encode at phase TT)
            if c['kind'] == 'Q' and c.get('init') == 'stored' and r in s.live and s.win(r) and (r, j) not in s.st:
                s.st[(r, j)] = dict(cc=int(te_all[r]))
        return super().layer(j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run_kernel, te_all)


def install2(hook):
    HK7.install(hook, ls126, d170, GS)          # hook.reenc (engine codec) + the stage-1 step_ls_h, replaced below
    def step_ls_h(GS_, s_, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
        hook._L[j] = L
        te_all = d170.TT.clone()

        def run():
            mode = d['mode']
            q9_step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode, msel=1, **d170.kw(j, d))
            L32, d32 = ls126.lay32(L, d, mode.shape[0])
            GS_.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
            q9_after(j)
        hook.layer(j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run, te_all)
    ls126.step_ls = step_ls_h


def eng_state(L, d, r, j):
    """effective Q9 matrix of row r: checkpoint decoded at phase TT - 1 + the ph pending tuples replayed from the carved storage (fp32)"""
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


def main():
    spec = json.load(open(A.spec)); prompts = spec['rows']
    hist = {}
    for l in open(A.hist):
        z = json.loads(l); hist[z['rid']] = z['gen']
    rows = []
    for x in prompts:
        h = hist[x['rid']][:A.steps + 1]
        for kind in ('E', 'K'):
            rows.append(dict(x, rid=f"{x['rid']}_{kind}", hist=h, after='forced', t_b=1, n_end=len(h), kind='Q'))
    MF = EF.MF; assert len(rows) <= MF, (len(rows), MF)
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    label, kv_pick, state, entry = G98.resolve('K3P')
    eng, ctx = EI.build(model, tok, att, label, kv_pick, state, graph=False)
    smp = ET.Sampler('prod')
    Tmax = ((max(len(x['prompt_ids']) + x['n_end'] for x in rows) + 16 + 1023) // 1024) * 1024
    if hasattr(eng.state_store, 'slices'): eng.state_store.slices = []
    out = dict(steps=A.steps, prompts=[x['rid'] for x in prompts], per_prompt={}, gate={})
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
        kr = [r for r, x in enumerate(rows) if x['rid'].endswith('_K')]
        B.apply_actions(eng, sl, [(r, ['stopq']) for r in kr], rid2row)      # hook rows: f32 = exact decode of the stored codes (queue empty)
        L0 = eng.state_store.lay[0]
        hook = Hook2(NL=len(sl.state['S']), H=L0.H, Hk=int(os.environ.get('E185_HK', '16')), dev=eng.dev)
        for r in kr: hook.add_arm(r, dict(kind='Q', p=9, t0=1, init='stored'))
        install2(hook)
        cmp = torch.load(A.cmp) if A.cmp else None
        rec = {x['rid']: dict(S_rel=[], kl=[], dlp=[], kl_graph=[], dlp_graph_max=[]) for x in prompts}
        for step in range(1, A.steps + 1):
            live = [r for r in range(len(rows))]
            hook.live = set(live); hook.n = {r: len(its[r]['_gen']) for r in live}; hook.pre_step()
            toks = torch.full((MF,), eng.pad_id, dtype=torch.long); toks[live] = torch.tensor([its[r]['next'] for r in live], dtype=torch.long)
            lg = eng.step(sl, toks, MF); hook.step_no += 1
            lsm = torch.log_softmax(lg.float().reshape(MF, -1), -1)
            for pi, x in enumerate(prompts):
                rE, rK = rid2row[x['rid'] + '_E'], rid2row[x['rid'] + '_K']
                tkn = int(x_hist(rows, rE)[step]) if step < len(x_hist(rows, rE)) else None
                pK, pE = lsm[rK], lsm[rE]
                R = rec[x['rid']]; R['kl'].append(float((pK.exp() * (pK - pE)).sum()))
                if tkn is not None: R['dlp'].append(float((pK[tkn] - pE[tkn]).abs()))
                if cmp is not None and step - 1 < cmp['lsm'].shape[1]:
                    ci = cmp['rids'].index(x['rid']); pg = cmp['lsm'][ci, step - 1].float().to(pE.device)
                    R['kl_graph'].append(float((pg.exp() * (pg - pE)).sum())); R['dlp_graph_max'].append(float((pg - pE.half().float()).abs().max()))
                sr = []
                for j, d in sl.state['S'].items():
                    L = eng.state_store.lay[j]; Se = eng_state(L, d, rE, j); Sk = d['f32'][rK]
                    sr.append(float((Se - Sk).norm() / Sk.norm().clamp_min(1e-30)))
                R['S_rel'].append(sr)
            for r in live:
                it = its[r]; n = len(it['_gen']); h = it['x']['hist']
                if n < len(h): it['_gen'].append(int(h[n])); it['next'] = int(h[n])
            if step in (1, 8, 9, 10, 18):
                print(f'[par187] step {step} ph {sorted(set(Q9["ph"][[rid2row[x["rid"] + "_E"] for x in prompts]].tolist()))} ' +
                      ' '.join(f"{x['rid']}: Smax {max(rec[x['rid']]['S_rel'][-1]):.2e} kl {rec[x['rid']]['kl'][-1]:.2e}" for x in prompts), flush=True)
    ok_all = True
    for x in prompts:
        R = rec[x['rid']]; smax = [max(z) for z in R['S_rel']]
        g1 = max(smax[:8]) <= 1.5e-3; g2 = float(np.median(smax)) <= 1e-3 and max(smax) <= 0.08; g3 = float(np.mean(R['kl'])) <= 2e-3
        out['per_prompt'][x['rid']] = dict(S_rel_max_by_step=smax, S_rel_by_layer_last=R['S_rel'][-1], pre_commit_max=max(smax[:8]), median=float(np.median(smax)), max=max(smax),
                                          kl_mean=float(np.mean(R['kl'])), kl_max=max(R['kl']), dlp_max=max(R['dlp']) if R['dlp'] else None,
                                          graph_vs_eager=dict(kl_mean=float(np.mean(R['kl_graph'])) if R['kl_graph'] else None, dlp_max=max(R['dlp_graph_max']) if R['dlp_graph_max'] else None),
                                          gate=dict(pre_commit=g1, state=g2, logits=g3))
        ok_all = ok_all and g1 and g2 and g3
    out['PASS'] = ok_all
    json.dump(out, open(A.out, 'w'), indent=1)
    print('[par187]', 'PASS' if ok_all else 'FAIL', json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ('S_rel_max_by_step', 'S_rel_by_layer_last')} for k, v in out['per_prompt'].items()}), flush=True)


def x_hist(rows, r): return rows[r]['hist']


if __name__ == '__main__': main()
