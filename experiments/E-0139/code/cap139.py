"""E-0139 p1 online replay / pricing wrapper (gs15 container aqrl_main; runs the E-0128 p76 harness UNCHANGED as the reference run: W4 AWQ weights,
K3 KV on, fp32 compute, fp32 state (plan F32), stride-16 chunked trace feeding) and, inside every GDN layer call, replays the layer's reference inputs
(q, k [l2-normed], v, g, beta of every token of every trace row) through
  REF  : exact fp32 recurrence (the deployed _fdec kernel with all heads width 32), own copy of the state, started from vLLM's prompt-end state;
  REP_b: the exact deployed codec (code74 fq125 _fdec: GGA scale choice / clipping, FP8 PW queue of 8, per-token re-rounding, eviction) for ALL heads at width b
         (heads are independent given the fixed reference inputs), prompt-end GGA via _fq MODE 0 (= apply_prefill), logical state O + queue;
  ONE_b: one-step residual  xi1_t = GGA_b(S_ref_t) - S_ref_t (no PW, queue empty) propagated under the reference gates/erasure
         D1_t = a_t (D1_{t-1} - beta_t (D1_{t-1} k_t) k_t^T) + xi1_t.
Price per head = sum_t || q_t^T D_t ||^2 (read projection of the error state; REP: D_t = S'_t - S_t; ONE: D1_t), per trace, then saved.
Also a stuck-cell proxy every 64 tokens and ref-vs-vLLM state check. usage: python cap139.py <p76 harness args...>  (env E139_OUT, E139_WIDTHS=2,3, E139_CHK=1)"""
import os, sys, json, time, atexit, importlib.util, runpy
import numpy as np
import torch

E128 = '/SSD/actquant_rloop/E-0128'
OUT = os.environ.get('E139_OUT', '/SSD/actquant_rloop/E-0139/out'); os.makedirs(OUT, exist_ok=True)
WIDTHS = [int(x) for x in os.environ.get('E139_WIDTHS', '2,3').split(',')]
CHK = os.environ.get('E139_CHK', '0') == '1'; WSQ = [b for b in WIDTHS if b != 32]
spec = importlib.util.spec_from_file_location('fq74', f'{E128}/code74/fq125.py'); fq74 = importlib.util.module_from_spec(spec); spec.loader.exec_module(fq74)
G = dict(layout=None, cap=None, dec=None, done={}, n_in=None, st={}, P={}, nt=None, step=0, chk={}, t0=time.time(), ntr=None)
H_, V_, K_, HK_ = 32, 128, 128, 16


def argval(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default


TR = json.load(open(f"{E128}/{argval('--traces')}")); NTR = int(argval('--n', len(TR)))
NIN = [t['n_in'] for t in TR]; G['ntr'] = NTR
WT = {}
_T = torch.load(f'{E128}/p52/urun/plan_U_st_0_0_3.pt', weights_only=False); _names = list(_T['plan'].keys()); assert len(_names) == 24
for j, nm in enumerate(_names): WT[j] = _T['plan'][nm][1].float().contiguous()


def alloc(j, dev):
    NS = NTR + 1
    s = dict(ref=torch.zeros(NS, H_, V_, K_, device=dev), W={}, D1={}, Q={}, Qs={}, WTd=WT[j].to(dev), snap={}, snapref=None)
    s['BW32'] = torch.full((H_,), 32, dtype=torch.int32, device=dev)
    s['HL'] = torch.arange(H_, dtype=torch.int32, device=dev)
    mk = lambda: (torch.zeros(NS, fq74.M_PW, H_, K_, dtype=torch.uint8, device=dev), torch.zeros(NS, fq74.M_PW, H_, device=dev), torch.zeros(NS, fq74.M_PW, H_, V_, dtype=torch.uint8, device=dev), torch.zeros(NS, fq74.M_PW, H_, device=dev))
    s['Q32'] = mk()
    for b in WIDTHS:
        s['W'][b] = torch.zeros(NS, H_, V_, K_, device=dev); s['Q'][b] = mk(); s['BW', b] = torch.full((H_,), b, dtype=torch.int32, device=dev); s['BL', b] = torch.full((H_,), b, dtype=torch.int32, device=dev)
        if b != 32:
            s['D1'][b] = torch.zeros(NS, H_, V_, K_, device=dev); s['snap', b] = torch.zeros(NS, H_, V_, K_, device=dev)
    s['snapref'] = torch.zeros(NS, H_, V_, K_, device=dev)
    s['SC'] = torch.zeros(NS, H_, V_, K_, device=dev); s['SCQ'] = mk()   # scratch for the one-step GGA
    return s


def acc(kind, b):
    key = (kind, b)
    if key not in G['P']: G['P'][key] = torch.zeros(NTR, 24, H_, dtype=torch.float64, device='cuda')
    return G['P'][key]


def fdec(S, sl, bw, wt, Q, qt, kt, vt, gt, bt, o):
    R = qt.shape[0]
    fq74._fdec[(R * H_,)](S, S.stride(0), S.stride(1), sl, bw, wt, qt, kt, vt, qt.stride(0), qt.stride(1), kt.stride(0), kt.stride(1), vt.stride(0), vt.stride(1), gt, bt, o,
                         Q[0], Q[1], Q[2], Q[3], K_ ** -0.5, bw, H=H_, REP=H_ // HK_, K=K_, V=V_, M=fq74.M_PW, FAST=fq74.S['fast'], SUBSET=0, HC=H_, NORM=0,
                         num_warps=fq74.S['nw'], enable_fp_fusion=False)


def fq0(S, sl, hl, bl, wt, Q):
    d = S
    fq74._fq[(sl.shape[0] * H_,)](S, S.stride(0), S.stride(1), sl, hl, bl, wt, d, d, d, 0, 0, 0, 0, 0, 0, d, d, d, 0, 0, Q[0], Q[1], Q[2], Q[3], 1.0, HC=H_, H=H_, REP=1, K=K_, V=V_,
                  M=fq74.M_PW, MODE=0, FAST=fq74.S['fast'], num_warps=fq74.S['nw'], enable_fp_fusion=False)


def l2(x): return x * (1.0 / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6))


@torch.no_grad()
def process(j, md, ssm_v, self_):
    lay = G['layout']; dev = ssm_v.device
    if j not in G['st']: G['st'][j] = alloc(j, dev)
    s = G['st'][j]
    nd = int(md.num_decodes); sv = md.non_spec_state_indices_tensor
    cap, dec = G['cap'], G['dec']
    rows = []   # dict(tr, n, q, k, v, g, b, prompt)
    cu = md.prefill_query_start_loc if md.num_prefills > 0 else None
    for r, (rid, n) in enumerate(lay):
        tr = int(rid[2:].split('-')[0]); d0 = G['done'].get(tr, 0)
        if r < nd:
            assert n == 1 and dec is not None
            q, k, v, g, bt = dec['q'][r:r + 1], dec['k'][r:r + 1], dec['v'][r:r + 1], dec['g'][r:r + 1], dec['b'][r:r + 1]
            rows.append(dict(tr=tr, n=1, q=q, k=k, v=v, g=g, b=bt, prompt=False, r=r))
        else:
            assert cap is not None
            p = r - nd; a0, a1 = int(cu[p]), int(cu[p + 1]); assert a1 - a0 == n
            hi = bool(md.prefill_has_initial_state[p])
            if not hi:
                assert d0 == 0 and n == NIN[tr], (rid, d0, n, NIN[tr]); rows.append(dict(tr=tr, n=n, prompt=True, r=r)); continue
            rows.append(dict(tr=tr, n=n, q=cap['q'][0, a0:a1], k=cap['k'][0, a0:a1], v=cap['v'][0, a0:a1], g=cap['g'][0, a0:a1], b=cap['beta'][0, a0:a1], prompt=False, r=r))
    for w in rows:
        if not w['prompt']: continue
        sl = torch.tensor([w['tr'] + 1], dtype=torch.int32, device=dev); S0 = ssm_v[int(sv[w['r']])]
        s['ref'][w['tr'] + 1] = S0
        for b in s['W']:
            s['W'][b][w['tr'] + 1] = S0
            if b == 32: continue
            fq0(s['W'][b], sl, s['HL'], s['BL', b], s['WTd'], s['Q'][b])
            s['D1'][b][w['tr'] + 1] = s['W'][b][w['tr'] + 1] - S0; s['snap', b][w['tr'] + 1] = s['W'][b][w['tr'] + 1]
        s['snapref'][w['tr'] + 1] = S0
    rows = [w for w in rows if not w['prompt']]
    if rows:
        R = len(rows); Tm = max(w['n'] for w in rows)
        trs = torch.tensor([w['tr'] for w in rows], device=dev); slot = (trs + 1).to(torch.int32)
        pad = lambda key, shp: torch.stack([torch.cat([w[key].float(), torch.zeros((Tm - w['n'],) + shp, device=dev)]) if w['n'] < Tm else w[key].float() for w in rows])
        Qb, Kb, Vb, Gb, Bb = pad('q', (HK_, K_)), pad('k', (HK_, K_)), pad('v', (H_, V_)), pad('g', (H_,)), pad('b', (H_,))
        if G.get('normed') is None:
            ip = [i_ for i_, w in enumerate(rows) if w['r'] >= nd]
            if ip:
                G['normed'] = bool(abs(float((Kb[ip[0], 0, 0] ** 2).sum()) - 1.0) < 1e-3); print('[cap139] chunk q/k already l2-normed:', G['normed'], flush=True)
        for i_, w in enumerate(rows):
            if w['r'] < nd or G.get('normed') is False: Qb[i_] = l2(Qb[i_]); Kb[i_] = l2(Kb[i_])
        ns = torch.tensor([w['n'] for w in rows], device=dev)
        ccount = {b: torch.zeros(R, H_, dtype=torch.float32, device=dev) for b in WSQ}; ccount1 = {b: torch.zeros(R, H_, dtype=torch.float32, device=dev) for b in WSQ}
        o = torch.empty(R, H_, V_, dtype=torch.bfloat16, device=dev)
        rep = H_ // HK_
        for t in range(Tm):
            valid = t < ns; sl = torch.where(valid, slot, torch.zeros_like(slot)); sli = slot.long()
            qt, kt, vt = Qb[:, t].contiguous(), Kb[:, t].contiguous(), Vb[:, t].contiguous(); gt, bt = Gb[:, t].contiguous(), Bb[:, t].contiguous()
            fdec(s['ref'], sl, s['BW32'], s['WTd'], s['Q32'], qt, kt, vt, gt, bt, o)
            qh = qt.repeat_interleave(rep, 1) * (K_ ** -0.5); kh = kt.repeat_interleave(rep, 1); a_ = gt.exp()[:, :, None, None]; be = bt[:, :, None, None]
            Sr = s['ref'][sli]; vm = valid[:, None].float()
            for b in s['W']:
                fdec(s['W'][b], sl, s[('BW', b)], s['WTd'], s['Q'][b], qt, kt, vt, gt, bt, o)
                Dr = s['W'][b][sli] - Sr
                rr = torch.einsum('rhvk,rhk->rhv', Dr, qh)
                if b == 32:
                    G['chk'][('rep32', j)] = max(G['chk'].get(('rep32', j), 0.0), float((Dr * valid[:, None, None, None]).abs().max())); continue
                ccount[b] += vm * (rr * rr).sum(-1)
                # one-step: GGA of the reference state, propagate
                s['SC'][1:R + 1] = Sr; sc_idx = torch.where(valid, torch.arange(1, R + 1, dtype=torch.int32, device=dev), torch.zeros_like(sl))
                fq0(s['SC'], sc_idx, s['HL'], s[('BL', b)], s['WTd'], s['SCQ'])
                xi = s['SC'][1:R + 1] - Sr
                D1 = s['D1'][b][sli]
                Dk = torch.einsum('rhvk,rhk->rhv', D1, kh)
                D1n = a_ * (D1 - be * Dk[..., None] * kh[:, :, None, :]) + xi
                D1n = torch.where(valid[:, None, None, None], D1n, D1)
                s['D1'][b][sli] = D1n
                r1 = torch.einsum('rhvk,rhk->rhv', D1n, qh)
                ccount1[b] += vm * (r1 * r1).sum(-1)
        for b in WSQ:
            acc('rep', b)[trs, j] += ccount[b].double(); acc('one', b)[trs, j] += ccount1[b].double()
        if j == 0: G['nt'] = G['nt'] if G['nt'] is not None else torch.zeros(NTR, dtype=torch.float64)
        # stuck-cell proxy + ref-vs-vLLM state check at chunk ends
        for i_, w in enumerate(rows):
            tr = w['tr']; d_end = G['done'].get(tr, 0) + w['n']; rel = d_end - NIN[tr]
            if j == 0: G['nt'][tr] += w['n']
            if w['r'] >= nd and CHK and rel % 512 == 0:
                vs = ssm_v[int(sv[w['r']])]; rf = s['ref'][tr + 1]
                G['chk'][('vllm_rel', j)] = max(G['chk'].get(('vllm_rel', j), 0.0), float((vs - rf).norm() / vs.norm()))
            if rel % 64 == 0 and rel > 0:
                Sr_ = s['ref'][tr + 1]; dR = (Sr_ - s['snapref'][tr + 1]).abs(); th = 0.05 * Sr_.pow(2).mean((1, 2), keepdim=True).sqrt()
                el = dR > th
                for b in WSQ:
                    Sw_ = s['W'][b][tr + 1]; dW = (Sw_ - s['snap', b][tr + 1]).abs(); stk = el & (dW < 0.1 * dR)
                    acc('stuck', b)[tr, j] += stk.sum((1, 2)).double(); acc('elig', b)[tr, j] += el.sum((1, 2)).double()
                    s['snap', b][tr + 1] = Sw_
                s['snapref'][tr + 1] = Sr_
    if j == 23:
        for (rid, n) in lay: tr = int(rid[2:].split('-')[0]); G['done'][tr] = G['done'].get(tr, 0) + n
        G['step'] += 1
        if G['step'] % 100 == 0: save(); print(f"[cap139] step {G['step']} {time.time() - G['t0']:.0f}s", flush=True)


def save():
    d = {f'{k}_{b}': v.cpu().numpy() for (k, b), v in G['P'].items()}
    d['ntok'] = (G['nt'].numpy() if G['nt'] is not None else np.zeros(NTR)); d['widths'] = np.array(WIDTHS)
    d['chk'] = np.array(json.dumps({f'{k[0]}_{k[1]}': v for k, v in G['chk'].items()}))
    np.savez(f'{OUT}/prices.npz', **d)


atexit.register(lambda: (save(), print('[cap139] saved', flush=True)))

# ---- patches (installed around fq125.install of the harness) -----------------------------------------------------------------------------------------
import fq125 as FQ
import vllm.v1.worker.gpu.model_runner as MR
_sort0 = MR.sort_batch_req_ids


def sort2(num_tokens_per_req, draft_tokens, decode_query_len):
    r = _sort0(num_tokens_per_req, draft_tokens, decode_query_len)
    G['layout'] = [(x, int(num_tokens_per_req[x])) for x in r] if all(str(x).startswith('sr') for x in r) else None
    return r


MR.sort_batch_req_ids = sort2
_inst0 = FQ.install


def inst2(plan):
    _inst0(plan)
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    C = QG.QwenGatedDeltaNetAttention; oc = C._forward_core
    ofd = FQ.fused_decode

    def fd2(ssm, idx, j, A_log, a, b, dt_bias, q, k, v):
        N = q.shape[0]
        G['dec'] = dict(q=q.float().clone(), k=k.float().clone(), v=v.float().clone(),
                        g=(-A_log.float().exp() * torch.nn.functional.softplus(a[:N].float() + dt_bias.float())).contiguous(), b=b[:N].float().sigmoid().contiguous())
        return ofd(ssm, idx, j, A_log, a, b, dt_bias, q, k, v)
    FQ.fused_decode = fd2

    def core2(self, mixed_qkv, b, a, core_attn_out):
        from vllm.forward_context import get_forward_context
        md = get_forward_context().attn_metadata; md = md.get(self.prefix) if isinstance(md, dict) else None
        if md is None or G['layout'] is None: return oc(self, mixed_qkv, b, a, core_attn_out)
        cg = self.chunk_gated_delta_rule
        if not getattr(cg, '_c139', False):
            ofm = cg._forward_method

            def fm(*a_, **k_):
                G['cap'] = {kk: (vv.detach() if torch.is_tensor(vv) else vv) for kk, vv in k_.items()}; return ofm(*a_, **k_)
            cg._forward_method = fm; cg._c139 = True
        G['cap'] = None; G['dec'] = None
        r = oc(self, mixed_qkv, b, a, core_attn_out)
        process(FQ._layer_j(self.prefix), md, self.kv_cache[1], self)
        return r
    C._forward_core = core2


FQ.install = inst2
sys.argv = [f'{E128}/code76/strided128_p76.py'] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
