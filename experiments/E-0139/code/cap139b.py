"""E-0139 p2 capture (nsm1 A7 check). Runs the E-0128 p76 F32 reference harness unchanged and, at ONE GDN layer E139_LAYER, replays the reference
inputs for all 32 heads at widths {2,3,4,6,8} with the deployed codec kernel (code74 fq125 _fdec, PW included). Layer-output error of head h at width w, per token:
  e_h,w = O_h [ N(emitted read_w) - N(fp32 ref read) ] * silu(z_h)      (N = the layer's per-head RMSNorm, O_h = head h's columns of out_proj)
Accumulates per trace the Gram G[(w,h),(w',g)] = sum_t <e_h,w, e_g,w'> (sufficient for every exchange term; vectors themselves are not kept) and the p1 state
read price L[w,h] = sum_t ||q^T (S_w - S_ref)||^2.  Checks: sum_h e_h,w vs the module's own norm+out_proj on all heads at width w; fp32 ref read vs vLLM's read.
Fixed before the run: stop rule is judged on the 20 same-byte two-head exchanges with largest |solo margin| (brief fallback; the facts file names none);
the p3-disputed 3<->4 set and all 3<->4 / 2<->3 exchanges are reported next to it."""
import os, sys, json, time, atexit, importlib.util, runpy
import numpy as np
import torch

E128 = '/SSD/actquant_rloop/E-0128'
OUT = os.environ.get('E139_OUT', '/SSD/actquant_rloop/E-0139/out'); os.makedirs(OUT, exist_ok=True)
WIDTHS = [2, 3, 4, 6, 8]; J = int(os.environ.get('E139_LAYER', '21')); STOP = int(os.environ.get('E139_STOP', '0'))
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
    s = dict(ref=torch.zeros(NS, H_, V_, K_, device=dev), W={}, Q={}, WTd=WT[j].to(dev))
    s['BW32'] = torch.full((H_,), 32, dtype=torch.int32, device=dev)
    s['HL'] = torch.arange(H_, dtype=torch.int32, device=dev)
    mk = lambda: (torch.zeros(NS, fq74.M_PW, H_, K_, dtype=torch.uint8, device=dev), torch.zeros(NS, fq74.M_PW, H_, device=dev), torch.zeros(NS, fq74.M_PW, H_, V_, dtype=torch.uint8, device=dev), torch.zeros(NS, fq74.M_PW, H_, device=dev))
    s['Q32'] = mk()
    for b in WIDTHS:
        s['W'][b] = torch.zeros(NS, H_, V_, K_, device=dev); s['Q'][b] = mk(); s['BW', b] = torch.full((H_,), b, dtype=torch.int32, device=dev)
    return s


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
def process(j, md, ssm_v, mod, xv, z, fn, fkw):
    """called from the wrapper of layer J's deployed fused gated RMSNorm (fn): xv = vLLM core read [Ntok, H, V], z = gate [Ntok, H, V]."""
    lay = G['layout']; dev = ssm_v.device
    if j not in G['st']: G['st'][j] = alloc(j, dev)
    s = G['st'][j]
    nd = int(md.num_decodes); sv = md.non_spec_state_indices_tensor
    cap, dec = G['cap'], G['dec']
    rows = []
    cu = md.prefill_query_start_loc if md.num_prefills > 0 else None
    for r, (rid, n) in enumerate(lay):
        tr = int(rid[2:].split('-')[0]); d0 = G['done'].get(tr, 0)
        if r < nd:
            assert n == 1 and dec is not None
            q, k, v, g, bt = dec['q'][r:r + 1], dec['k'][r:r + 1], dec['v'][r:r + 1], dec['g'][r:r + 1], dec['b'][r:r + 1]
            rows.append(dict(tr=tr, n=1, q=q, k=k, v=v, g=g, b=bt, prompt=False, r=r, z0=r))
        else:
            assert cap is not None
            p = r - nd; a0, a1 = int(cu[p]), int(cu[p + 1]); assert a1 - a0 == n
            if not bool(md.prefill_has_initial_state[p]):
                assert d0 == 0 and n == NIN[tr], (rid, d0, n, NIN[tr]); s['ref'][tr + 1] = ssm_v[int(sv[r])]
                sl = torch.tensor([tr + 1], dtype=torch.int32, device=dev)
                for b in WIDTHS:
                    s['W'][b][tr + 1] = s['ref'][tr + 1]
                    fq0(s['W'][b], sl, s['HL'], s['BW', b], s['WTd'], s['Q'][b])
                continue
            rows.append(dict(tr=tr, n=n, q=cap['q'][0, a0:a1], k=cap['k'][0, a0:a1], v=cap['v'][0, a0:a1], g=cap['g'][0, a0:a1], b=cap['beta'][0, a0:a1], prompt=False, r=r, z0=nd + a0))
    if not rows: return
    R = len(rows); Tm = max(w['n'] for w in rows)
    trs = [w['tr'] for w in rows]; slot = torch.tensor([t + 1 for t in trs], dtype=torch.int32, device=dev)
    pad = lambda key, shp: torch.stack([torch.cat([w[key].float(), torch.zeros((Tm - w['n'],) + shp, device=dev)]) if w['n'] < Tm else w[key].float() for w in rows])
    Qb, Kb, Vb, Gb, Bb = pad('q', (HK_, K_)), pad('k', (HK_, K_)), pad('v', (H_, V_)), pad('g', (H_,)), pad('b', (H_,))
    if G.get('normed') is None:
        ip = [i_ for i_, w in enumerate(rows) if w['r'] >= nd]
        if ip:
            G['normed'] = bool(abs(float((Kb[ip[0], 0, 0] ** 2).sum()) - 1.0) < 1e-3); print('[cap139b] chunk q/k already l2-normed:', G['normed'], flush=True)
    for i_, w in enumerate(rows):
        if w['r'] < nd or G.get('normed') is False: Qb[i_] = l2(Qb[i_]); Kb[i_] = l2(Kb[i_])
    ns = torch.tensor([w['n'] for w in rows], device=dev)
    o = torch.empty(R, H_, V_, dtype=torch.bfloat16, device=dev); rep = H_ // HK_; nW = len(WIDTHS)
    ORef = torch.zeros(R, Tm, H_, V_, device=dev); OW = torch.zeros(nW, R, Tm, H_, V_, device=dev)
    price = torch.zeros(nW, R, H_, device=dev)
    sli = slot.long()
    for t in range(Tm):
        valid = t < ns; sl = torch.where(valid, slot, torch.zeros_like(slot))
        qt, kt, vt = Qb[:, t].contiguous(), Kb[:, t].contiguous(), Vb[:, t].contiguous(); gt, bt = Gb[:, t].contiguous(), Bb[:, t].contiguous()
        fdec(s['ref'], sl, s['BW32'], s['WTd'], s['Q32'], qt, kt, vt, gt, bt, o)
        qh = qt.repeat_interleave(rep, 1) * (K_ ** -0.5); Sr = s['ref'][sli]
        ORef[:, t] = torch.einsum('rhvk,rhk->rhv', Sr, qh)
        for i, b in enumerate(WIDTHS):
            fdec(s['W'][b], sl, s['BW', b], s['WTd'], s['Q'][b], qt, kt, vt, gt, bt, o)
            OW[i, :, t] = o.float()
            rr = torch.einsum('rhvk,rhk->rhv', s['W'][b][sli] - Sr, qh)
            price[i] += valid[:, None].float() * (rr * rr).sum(-1)
    # layer-output error vectors
    W = mod.out_proj.weight; assert W.dtype == torch.float32 and W.shape[1] == H_ * V_, (W.dtype, W.shape)
    Wh = W.reshape(W.shape[0], H_, V_)
    zr = torch.stack([torch.cat([z[w['z0']:w['z0'] + w['n']], torch.zeros(Tm - w['n'], H_, V_, device=dev)]) for w in rows]).float()
    xr = torch.stack([torch.cat([xv[w['z0']:w['z0'] + w['n']], torch.zeros(Tm - w['n'], H_, V_, device=dev, dtype=xv.dtype)]) for w in rows]).float()
    vm = (torch.arange(Tm, device=dev)[None, :] < ns[:, None])
    z2 = zr.reshape(R * Tm, H_ * V_).contiguous()

    def norm(x):
        x2 = x.reshape(R * Tm, H_ * V_).clone(); out = torch.empty_like(x2)
        fn(x=x2, z=z2, out=out, **fkw)
        return out.reshape(R, Tm, H_, V_)
    nref = norm(ORef)
    D = torch.stack([(norm(OW[i]) - nref) * vm[:, :, None, None] for i in range(nW)])      # [nW,R,T,H,V]
    E = torch.einsum('wrthv,dhv->wrthd', D, Wh)
    chk = G['chk']
    chk['read_rel'] = max(chk.get('read_rel', 0.0), float(((xr - ORef) * vm[:, :, None, None]).norm() / (ORef * vm[:, :, None, None]).norm()))
    ref_out = mod.out_proj(nref.reshape(R * Tm, -1))[0]
    for i, b in enumerate(WIDTHS):
        tot = (mod.out_proj(norm(OW[i]).reshape(R * Tm, -1))[0] - ref_out) * vm.reshape(-1, 1)
        sm = E[i].sum(2).reshape(R * Tm, -1)
        chk[f'sum_rel_{b}'] = max(chk.get(f'sum_rel_{b}', 0.0), float((tot - sm).norm() / tot.norm()))
    if 'G' not in G['P']:
        G['P']['G'] = torch.zeros(NTR, nW * H_, nW * H_, dtype=torch.float64, device=dev); G['P']['L'] = torch.zeros(NTR, nW, H_, dtype=torch.float64, device=dev)
        G['nt'] = torch.zeros(NTR, dtype=torch.float64)
    for r, w in enumerate(rows):
        A = E[:, r, :w['n']].permute(0, 2, 1, 3).reshape(nW * H_, -1)
        G['P']['G'][w['tr']] += (A @ A.T).double(); G['P']['L'][w['tr']] += price[:, r].double(); G['nt'][w['tr']] += w['n']


def save():
    if 'G' not in G['P']: return
    np.savez(f'{OUT}/gram.npz', G=G['P']['G'].cpu().numpy(), L=G['P']['L'].cpu().numpy(), ntok=G['nt'].numpy(), widths=np.array(WIDTHS), layer=np.array(J),
             chk=np.array(json.dumps(G['chk'])))


atexit.register(lambda: (save(), print('[cap139b] saved', G['chk'], flush=True)))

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

    def wrap(self_, ofn):
        def f(**kw):
            p = G.get('pend')
            if p is None: return ofn(**kw)
            G['pend'] = None
            md, _ = p
            xv = kw['x'].detach().clone().reshape(-1, H_, V_); z = kw['z'].detach().clone().reshape(-1, H_, V_)
            res = ofn(**kw)
            fkw = {k: v for k, v in kw.items() if k not in ('x', 'z', 'out')}
            process(J, md, self_.kv_cache[1], self_, xv, z, ofn, fkw)
            G['nhook'] = G.get('nhook', 0) + 1
            return res
        return f

    def core2(self, mixed_qkv, b, a, core_attn_out):
        from vllm.forward_context import get_forward_context
        md = get_forward_context().attn_metadata; md = md.get(self.prefix) if isinstance(md, dict) else None
        if md is None or G['layout'] is None: return oc(self, mixed_qkv, b, a, core_attn_out)
        j = FQ._layer_j(self.prefix)
        if j == J:
            if not getattr(self, '_c139', False): assert self._fused_gdn_gated_rms_norm is not None; self._fused_gdn_gated_rms_norm = wrap(self, self._fused_gdn_gated_rms_norm); self._c139 = True
            assert G.get('pend') is None, 'norm hook did not fire'
            cg = self.chunk_gated_delta_rule
            if not getattr(cg, '_c139', False):
                ofm = cg._forward_method

                def fm(*a_, **k_):
                    G['cap'] = {kk: (vv.detach() if torch.is_tensor(vv) else vv) for kk, vv in k_.items()}; return ofm(*a_, **k_)
                cg._forward_method = fm; cg._c139 = True
            G['cap'] = None; G['dec'] = None
        r = oc(self, mixed_qkv, b, a, core_attn_out)
        if j == J: G['pend'] = (md, self)
        if j == 23:
            for (rid, n) in G['layout']: tr = int(rid[2:].split('-')[0]); G['done'][tr] = G['done'].get(tr, 0) + n
            G['step'] += 1
            if G['step'] % 100 == 0: save(); print(f"[cap139b] step {G['step']} {time.time() - G['t0']:.0f}s nhook {G.get('nhook')} chk {G['chk']}", flush=True)
            if STOP and G['step'] >= STOP: save(); print('[cap139b] STOP', G.get('nhook'), G['chk'], flush=True); os._exit(0)
        return r
    C._forward_core = core2


FQ.install = inst2
sys.argv = [f'{E128}/code76/strided128_p76.py'] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
