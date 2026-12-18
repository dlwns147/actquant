"""E-0156 p3 step 1 check: fqpace (engine path) vs the repository's codec (StateQuant @71d6db6, statequant.presets.pace48 / patch._round_activation).
usage (gs15, one free GPU, env128a.sh + PYTHONPATH with StateQuant src): python test_pace.py A|B  -> json lines.
A: codec only, random + heavy-tailed states, 3 layers of the real masks, per head; B: wrapper (vLLM decode kernel + INT8 k/v + rounding at len % 8 == 0)
vs a torch recurrence with the repository's quantizer, 4 rows of different lengths, 40 tokens; also rounding switched off == plain vLLM kernel."""
import sys, json, torch, math
sys.path.insert(0, '/SSD/actquant_rloop/E-0156/code_p3')
import fqpace
import statequant as sq
from statequant.patch import _round_activation
dev = 'cuda'; torch.manual_seed(0)
MASKS = '/SSD/actquant_rloop/E-0156/results/pace48_masks.json'
fqpace.load_masks(MASKS)
meth = sq.pace48()                                 # paper=True preset: lo / hi quantizers as published
meth.masks = {j: torch.tensor(fqpace.S['masks'][j], dtype=torch.bool) for j in range(24)}
assert torch.equal(fqpace.hadamard128(dev), sq.quantizer.hadamard(128, dev)), 'hadamard differs'
mode = sys.argv[1]
H, K, V = 32, 128, 128

def perhead(a, b):  # a, b [..., H, X]: max abs diff / max |b| per head -> (max over heads, per-head list)
    a = a.reshape(a.shape[0], a.shape[1], -1); b = b.reshape(b.shape[0], b.shape[1], -1)
    return (a - b).abs().amax(-1) / b.abs().amax(-1).clamp_min(1e-30)

def engine_round(S_ref_layout, j, force=True):
    """S [B,H,K,V] canonical -> engine layout [NS,H,V,K], rows 1..B, run the kernel, return canonical."""
    B = S_ref_layout.shape[0]
    ssm = torch.zeros(B + 1, H, V, K, device=dev); ssm[1:] = S_ref_layout.transpose(-1, -2)
    idx = torch.arange(1, B + 1, device=dev, dtype=torch.int32)
    fqpace.S['lay'].clear()
    fqpace.round_rows(ssm, idx, None, j, force=True)
    return ssm[1:].transpose(-1, -2).contiguous()

if mode == 'A':
    out = []
    for j in (0, 5, 23):
        for kind in ('gauss', 'heavy', 'lowrank'):
            B = 6
            if kind == 'gauss': S = torch.randn(B, H, K, V, device=dev) * 0.05
            elif kind == 'heavy': S = torch.randn(B, H, K, V, device=dev).pow(3) * 0.02
            else: S = torch.randn(B, H, K, 8, device=dev) @ torch.randn(B, H, 8, V, device=dev) * 0.02 + torch.randn(B, H, K, V, device=dev) * 1e-3
            ref = meth.quantize(S, j)
            eng = engine_round(S, j)
            hi = torch.tensor(fqpace.S['masks'][j], dtype=torch.bool, device=dev)
            rel = perhead(eng, ref)  # [B,H]
            eq = (eng == ref).float().mean((0, 2, 3))
            out.append(dict(layer=j, kind=kind, max_rel_lo=float(rel[:, ~hi].max()), max_rel_hi=float(rel[:, hi].max()),
                            frac_equal_lo=float(eq[~hi].min()), frac_equal_hi=float(eq[hi].min()),
                            max_abs_lo=float((eng - ref)[:, ~hi].abs().max()), max_abs_hi=float((eng - ref)[:, hi].abs().max()),
                            vs_input_rel_lo=float(perhead(ref.reshape(B, H, -1), S.reshape(B, H, -1))[:, ~hi].max())))
    print(json.dumps(dict(test='A', rows=out)))
else:
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    ofs0 = QG.fused_sigmoid_gating_delta_rule_update
    # install only the wrapper part (no engine): replicate install() without _forward_core
    import types
    fqpace.S['ofs'] = ofs0
    j = 5; N = 4; NS = N + 2; HK = 16; T = 40
    A_log = (torch.randn(H, device=dev) * 0.5 - 1.0); dt_bias = torch.randn(H, device=dev) * 0.5
    start = torch.tensor([0, 5, 13, 250], device=dev)
    idx = torch.tensor([2, 3, 4, 5], device=dev, dtype=torch.int32)
    # build the wrapper by calling install's closure: easiest is to import fsg via a fake class
    class _C:  # minimal stand-in for install(): reuse the closure by exec of install's body on a fake module
        pass
    import importlib
    fqpace.install(MASKS) if not getattr(QG.QwenGatedDeltaNetAttention, '_e156p', False) else None
    wrap = QG.fused_sigmoid_gating_delta_rule_update
    def run(off):
        torch.manual_seed(1)
        fqpace.S['off'] = off
        ssm = torch.zeros(NS, H, V, K, device=dev)
        ref = torch.zeros(N, H, K, V, device=dev)
        res = []
        for t in range(T):
            q = torch.randn(1, N, HK, K, device=dev).bfloat16(); k = torch.randn(1, N, HK, K, device=dev).bfloat16(); v = (torch.randn(1, N, H, V, device=dev) * 0.5).bfloat16()
            a = torch.randn(N, H, device=dev).bfloat16(); b = torch.randn(N, H, device=dev).bfloat16()
            lens = start + t + 1
            fqpace.S['cur'] = j; fqpace.S['lens'] = lens
            cu = torch.arange(N + 1, device=dev, dtype=torch.int32)
            o, _ = wrap(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=ssm, inplace_final_state=True, cu_seqlens=cu,
                        ssm_state_indices=idx, use_qk_l2norm_in_kernel=True, beta_scale=1.0)
            fqpace.S['cur'] = None
            # reference recurrence (fp32) on the REFERENCE state, with INT8 k/v unless off
            kk = k if off else _round_activation(k.float(), 8).to(k.dtype); vv_ = v if off else _round_activation(v.float(), 8).to(v.dtype)
            g = -A_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias); beta = b.float().sigmoid()
            qn = q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6) * K ** -0.5
            kn = kk.float() * torch.rsqrt(kk.float().square().sum(-1, keepdim=True) + 1e-6)
            qn, kn = qn[0].repeat_interleave(H // HK, 1), kn[0].repeat_interleave(H // HK, 1)       # [N,H,K]
            ref = ref * g.exp()[:, :, None, None]
            delta = (vv_[0].float() - torch.einsum('nhkv,nhk->nhv', ref, kn)) * beta[:, :, None]
            ref = ref + kn[:, :, :, None] * delta[:, :, None, :]
            oref = torch.einsum('nhkv,nhk->nhv', ref, qn)
            if not off:
                hit = (lens % 8 == 0)
                if bool(hit.any()):
                    rq = meth.quantize(ref, j)
                    ref = torch.where(hit[:, None, None, None], rq, ref)
            eng = ssm[2:6].transpose(-1, -2)
            res.append(dict(t=t, hit=[bool(x) for x in (lens % 8 == 0)], o_rel=float(perhead(o[0].float(), oref).max()), s_rel=float(perhead(eng, ref).max()),
                            s_abs=float((eng - ref).abs().max())))
            ref = ref  # reference keeps its own state (error accumulates as in a real run)
        return res
    on = run(False); off = run(True)
    print(json.dumps(dict(test='B', on=[r for r in on if r['t'] in (0, 1, 7, 8, 15, 16, 23, 31, 39)], max_o_rel_on=max(r['o_rel'] for r in on), max_s_rel_on=max(r['s_rel'] for r in on),
                          off_max_o_rel=max(r['o_rel'] for r in off), off_max_s_rel=max(r['s_rel'] for r in off), off_max_s_abs=max(r['s_abs'] for r in off))))
