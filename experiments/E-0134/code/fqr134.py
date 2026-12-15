"""E-0134 p1 step 1: fixed-basis rank-r GDN recurrence run IN PLACE on vLLM's own fp32 ssm_state (accuracy emulation, as fq125 for GGA/PW).
The state of every GDN head always lies in span(U_h) (U [K, r] orthonormal, per layer / head, fitted once): stored S = U C.
 prompt end : S <- U (U^T S)                       (vLLM's native chunked prefill, then projection of the terminal state)
 decode     : C <- a C; kv = C^T p; C <- C + p ((v - kv) beta)^T; o = C^T z   (p = U^T k, z = U^T q; q, k l2-normed eps 1e-6, q * K^-0.5), carried as S = U C in vLLM's buffer:
             S <- a S; kv = S^T k_p; S <- S + k_p ((v - kv) beta)^T; o = S^T q_p with k_p = U p, q_p = U z (exact identity while S in span U)
Exactly the reduced recurrence of step0_fit.red_run / step0_kernel._rdec (the C <-> S round trip is exact up to fp32 rounding since S in span U).
Byte ledger (not realised here, as for fq125): fp32 coefficients r*V per head + projector share, charged via --state-bytes.
usage: fqr134.install(bases_pt, name) with name e.g. 'fit:48' / 'pca:48', BEFORE vllm.LLM(...)."""
import os
import torch, triton
import triton.language as tl

STATS = dict(dec_launch=0, pre_launch=0)
S = dict(U={}, R=0, name='', nw=int(os.environ.get('E134_NW', '4')), cur=None)

@triton.jit
def _rd(SSM, s_n, s_h, IDX, U, u_h, Qp, Kp, Vp, sq_n, sq_h, sk_n, sk_h, sv_n, sv_h, Gp, Bp, Op, scale,
        H: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, V: tl.constexpr, R: tl.constexpr, RB: tl.constexpr):
    pid = tl.program_id(0); n = pid // H; h = pid % H
    slot = tl.load(IDX + n).to(tl.int64); ok = slot > 0
    kk = tl.arange(0, K); vv = tl.arange(0, V); rr = tl.arange(0, RB); rm = rr < R
    base = tl.where(ok, slot, 0) * s_n + h * s_h
    off = kk[:, None] + vv[None, :] * K
    hk = h // REP
    q = tl.load(Qp + n * sq_n + hk * sq_h + kk).to(tl.float32); k = tl.load(Kp + n * sk_n + hk * sk_h + kk).to(tl.float32)
    q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6)); q = q * scale
    a = tl.exp(tl.load(Gp + n * H + h)); beta = tl.load(Bp + n * H + h)
    vnew = tl.load(Vp + n * sv_n + h * sv_h + vv).to(tl.float32)
    Um = tl.load(U + h * u_h + kk[:, None] * R + rr[None, :], mask=rm[None, :], other=0.0)
    p = tl.sum(Um * k[:, None], 0); z = tl.sum(Um * q[:, None], 0)
    kp = tl.sum(Um * p[None, :], 1); qp = tl.sum(Um * z[None, :], 1)            # k_p = U U^T k, q_p = U U^T q  (S = U C stays in span U)
    x = tl.load(SSM + base + off, mask=ok & (off >= 0), other=0.0)
    st = x * a
    kv = tl.sum(st * kp[:, None], 0)                                           # = C^T p
    st = st + kp[:, None] * ((vnew - kv) * beta)[None, :]                      # S <- aS + k_p delta^T  (= U (C + p delta^T))
    o = tl.sum(st * qp[:, None], 0)                                            # = C^T z
    tl.store(SSM + base + off, st, mask=ok & (off >= 0))
    tl.store(Op + (n * H + h) * V + vv, o.to(tl.bfloat16))

def _U(j, dev):
    u = S['U'].get(j)
    if u is None or u.device != torch.device(dev):
        u = S['U'][j].to(dev).contiguous() if not isinstance(u, torch.Tensor) else u.to(dev).contiguous(); S['U'][j] = u
    return u

def rdecode(ssm, idx, j, A_log, a, b, dt_bias, q, k, v):
    U = _U(j, ssm.device); N = q.shape[0]; NS, H, V, K = ssm.shape; HK = k.shape[1]; R = U.shape[2]
    assert q.stride(2) == 1 and k.stride(2) == 1 and v.stride(2) == 1 and ssm.stride(3) == 1 and ssm.stride(2) == K
    g = (-A_log.float().exp() * torch.nn.functional.softplus(a[:N].float() + dt_bias.float())).contiguous()
    beta = b[:N].float().sigmoid().contiguous()
    o = torch.empty(1, N, H, V, dtype=v.dtype, device=v.device)
    _rd[(N * H,)](ssm, ssm.stride(0), ssm.stride(1), idx, U, U.stride(0), q, k, v, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                  v.stride(0), v.stride(1), g, beta, o, K ** -0.5, H=H, REP=H // HK, K=K, V=V, R=R, RB=triton.next_power_of_2(R), num_warps=S['nw'], enable_fp_fusion=False)
    STATS['dec_launch'] += 1
    return o

def project_prefill(ssm, idx, j):
    U = _U(j, ssm.device); ii = idx[idx > 0].long()
    if ii.numel() == 0: return
    x = ssm[ii]                                            # [n, H, V, K]
    c = torch.einsum('nhvk,hkr->nhvr', x, U)
    ssm[ii] = torch.einsum('nhvr,hkr->nhvk', c, U)
    STATS['pre_launch'] += 1

def _layer_j(prefix):
    i = int(prefix.split('layers.')[1].split('.')[0]); assert i % 4 != 3, prefix
    return i - i // 4

def install(bases_pt, name):
    d = torch.load(bases_pt, map_location='cpu')
    S['U'] = {int(j): d[j][name].float().contiguous() for j in d}; S['name'] = name; S['R'] = S['U'][0].shape[2]
    assert len(S['U']) == 24
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    C = QG.QwenGatedDeltaNetAttention
    assert not getattr(C, '_e98', False) and not getattr(C, '_e125', False)
    if getattr(C, '_e134', False): return
    ofs = QG.fused_sigmoid_gating_delta_rule_update

    def fsg(A_log, a, b, dt_bias, q, k, v, initial_state=None, inplace_final_state=True, cu_seqlens=None, ssm_state_indices=None,
            num_accepted_tokens=None, use_qk_l2norm_in_kernel=False, beta_scale=1.0, **kw):
        j = S['cur']
        if j is not None and num_accepted_tokens is None:
            assert use_qk_l2norm_in_kernel and float(beta_scale) == 1.0 and q.shape[0] == 1 and inplace_final_state
            N = q.shape[1]
            return rdecode(initial_state, ssm_state_indices[:N], j, A_log, a, b, dt_bias, q[0], k[0], v[0]), None
        return ofs(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=initial_state, inplace_final_state=inplace_final_state,
                   cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices, num_accepted_tokens=num_accepted_tokens,
                   use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, beta_scale=beta_scale, **kw)
    QG.fused_sigmoid_gating_delta_rule_update = fsg
    ofc = C._forward_core

    def core(self, mixed_qkv, b, a, core_attn_out):
        from vllm.forward_context import get_forward_context
        md = get_forward_context().attn_metadata
        md = md.get(self.prefix) if isinstance(md, dict) else None
        if md is None: return ofc(self, mixed_qkv, b, a, core_attn_out)
        assert not (self.use_replayssm or self.enable_packed_recurrent_decode or self.enable_fused_gdn_spec_decode), 'unsupported GDN path'
        assert md.spec_sequence_masks is None
        j = _layer_j(self.prefix); S['cur'] = j
        try: r = ofc(self, mixed_qkv, b, a, core_attn_out)
        finally: S['cur'] = None
        if md.num_prefills > 0: project_prefill(self.kv_cache[1], md.prefill_state_indices, j)
        return r
    C._forward_core = core; C._e134 = True
    print(f'[fqr134] reduced GDN recurrence in place: basis {bases_pt} {name} rank {S["R"]} {STATS}', flush=True)
