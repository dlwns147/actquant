"""E-0098 exec_10: fused one-token gated delta rule (decode) for engine98f rows WITHOUT a state codec (A rows, fp, S4 = U2 + 16-bit state).
Replaces the module's recurrent_gated_delta_rule for 1-token calls (torch fallback: ~8 passes over the fp32 state per layer; here one
read and one write). Math (the HF torch fallback's, fp32): q, k l2-normalised (x * rsqrt(sum x^2 + 1e-6)) when asked, q *= dk^-0.5;
S <- S * exp(g); kv = S^T k; delta = (v - kv) * beta; S <- S + k delta^T; o = S^T q. The state is updated IN PLACE in the cache tensor
(returned as the final state). Program = (row, head, 32-column block of dv): row-local, fixed shapes -> batch invariant.
Not bitwise equal to the fallback (other summation order); `check` compares with the original function on the same inputs."""
import torch, triton, triton.language as tl

STATS = dict(fused=0, fallback=0, checked=0, max_abs_o=0.0, max_abs_S=0.0)


@triton.jit
def _gdn1(Qp, Kp, Vp, Gp, Bp, S, O, scale, H: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr, L2: tl.constexpr):
    bh = tl.program_id(0); vb = tl.program_id(1)
    k_ = tl.arange(0, DK); v_ = vb * BV + tl.arange(0, BV)
    q = tl.load(Qp + bh * DK + k_).to(tl.float32); k = tl.load(Kp + bh * DK + k_).to(tl.float32)
    if L2:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    v = tl.load(Vp + bh * DV + v_).to(tl.float32)
    g = tl.exp(tl.load(Gp + bh).to(tl.float32)); beta = tl.load(Bp + bh).to(tl.float32)
    sp = S + bh.to(tl.int64) * DK * DV + k_[:, None] * DV + v_[None, :]
    st = tl.load(sp) * g
    kv = tl.sum(st * k[:, None], 0)
    delta = (v - kv) * beta
    st = st + k[:, None] * delta[None, :]
    tl.store(sp, st)
    tl.store(O + bh * DV + v_, tl.sum(st * q[:, None], 0))


def make(orig, check=False):
    def fn(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kw):
        kw = {k_: v_ for k_, v_ in kw.items() if v_ is not None}          # exec_11: HF passes cu_seqlens=None (exec_10: every call fell back)
        B, T, Hk, DK = key.shape; Hh = value.shape[2]; DV = value.shape[-1]
        ok = (T == 1 and initial_state is not None and initial_state.dtype == torch.float32 and query.shape[2] == Hk and Hh % Hk == 0
              and initial_state.is_contiguous() and not kw)
        if not ok:
            STATS['fallback'] += 1
            return orig(query, key, value, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
        ref = None
        if check:
            ref = orig(query, key, value, g=g, beta=beta, initial_state=initial_state.clone(), output_final_state=True, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
        if Hh != Hk:                                                       # exec_11: grouped value heads (Qwen3.5: 16 key / 32 value heads), as HF's function
            query = query.repeat_interleave(Hh // Hk, dim=2); key = key.repeat_interleave(Hh // Hk, dim=2)
        q = query.reshape(B * Hh, DK).contiguous(); k = key.reshape(B * Hh, DK).contiguous(); v = value.reshape(B * Hh, DV).contiguous()
        o = torch.empty(B * Hh, DV, device=value.device, dtype=torch.float32)
        _gdn1[(B * Hh, DV // 32)](q, k, v, g.reshape(-1).contiguous(), beta.reshape(-1).contiguous(), initial_state, o, DK ** -0.5,
                                   H=Hh, DK=DK, DV=DV, BV=32, L2=bool(use_qk_l2norm_in_kernel), num_warps=4)
        out = o.view(B, 1, Hh, DV).to(value.dtype)
        STATS['fused'] += 1
        if ref is not None:
            STATS['checked'] += 1
            STATS['max_abs_o'] = max(STATS['max_abs_o'], float((ref[0].float() - out.float()).abs().max()))
            STATS['max_abs_S'] = max(STATS['max_abs_S'], float((ref[1].float() - initial_state).abs().max()))
        return out, (initial_state if output_final_state else None)
    return fn


def install(model, check=False):
    """patch the one-token recurrence of every GatedDeltaNet: an instance attribute named *recurrent_gated_delta_rule* if the module has one,
    else the module-level function of that name in the modeling file (looked up at call time). Returns the list of patched names."""
    import sys
    done = []
    for m in model.modules():
        if not type(m).__name__.endswith('GatedDeltaNet'): continue
        for a in list(vars(m)):
            if 'recurrent_gated_delta_rule' in a and 'chunk' not in a and callable(getattr(m, a)):
                if not hasattr(m, '_gdn_orig_' + a): setattr(m, '_gdn_orig_' + a, getattr(m, a))
                setattr(m, a, make(getattr(m, '_gdn_orig_' + a), check)); done.append('attr:' + a)
        mod = sys.modules[type(m).__module__]
        for a in dir(mod):
            if 'recurrent_gated_delta_rule' in a and 'chunk' not in a and not getattr(getattr(mod, a), '_gdn98f', False):
                f = make(getattr(mod, a), check); f._gdn98f = True; setattr(mod, a, f); done.append(f'{mod.__name__}.{a}')
    return sorted(set(done))
