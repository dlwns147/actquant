"""E-0126 p4: one-launch causal_conv1d_update (decode, seq 1, kernel 4, no bias, silu) for transformers' Qwen3_5 linear-attention layers.
The torch fallback is cat + copy_ + depthwise conv + slice + silu + cast (~6 kernels x 24 layers, ~6 ms of a 66 ms step at 512 rows).
Arithmetic as the fallback: fp32 sum over the 4 taps in tap order (fma or mul+add per E126_CONV_FMA), round to bf16, silu in fp32 with
libdevice expf / IEEE division, round to bf16. Env E126_CONV=1 patches modeling_qwen3_5.causal_conv1d_update (import this module after engine98y).
usage (unit test): python convk126.py test"""
import os, sys
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

FMA = os.environ.get('E126_CONV_FMA', '1') == '1'


@triton.jit
def _conv_upd(X, S, Wt, O, C, sxb, sxc, ssb, ssc, ssk, swc, swk, sob, soc, BC: tl.constexpr, FMA: tl.constexpr, ACT: tl.constexpr, SL: tl.constexpr):
    """state length SL (3 or 4): taps = last 3 state entries + x; new state = last SL entries of [state, x]."""
    b = tl.program_id(0); c = tl.program_id(1) * BC + tl.arange(0, BC); m = c < C
    base = S + b * ssb + c * ssc
    x = tl.load(X + b * sxb + c * sxc, mask=m, other=0.0)
    s0 = tl.load(base + (SL - 3) * ssk, mask=m, other=0.0); s1 = tl.load(base + (SL - 2) * ssk, mask=m, other=0.0); s2 = tl.load(base + (SL - 1) * ssk, mask=m, other=0.0)
    w0 = tl.load(Wt + c * swc, mask=m, other=0.0).to(tl.float32); w1 = tl.load(Wt + c * swc + swk, mask=m, other=0.0).to(tl.float32)
    w2 = tl.load(Wt + c * swc + 2 * swk, mask=m, other=0.0).to(tl.float32); w3 = tl.load(Wt + c * swc + 3 * swk, mask=m, other=0.0).to(tl.float32)
    if FMA:
        a = s0.to(tl.float32) * w0
        a = libdevice.fma(s1.to(tl.float32), w1, a); a = libdevice.fma(s2.to(tl.float32), w2, a); a = libdevice.fma(x.to(tl.float32), w3, a)
    else:
        a = s0.to(tl.float32) * w0 + s1.to(tl.float32) * w1 + s2.to(tl.float32) * w2 + x.to(tl.float32) * w3
    y = a.to(tl.bfloat16).to(tl.float32)
    if ACT:
        y = libdevice.div_rn(y, 1.0 + libdevice.exp(-y))
    tl.store(O + b * sob + c * soc, y.to(tl.bfloat16), mask=m)
    if SL == 4:
        tl.store(base, s0, mask=m); tl.store(base + ssk, s1, mask=m); tl.store(base + 2 * ssk, s2, mask=m); tl.store(base + 3 * ssk, x, mask=m)
    else:
        tl.store(base, s1, mask=m); tl.store(base + ssk, s2, mask=m); tl.store(base + 2 * ssk, x, mask=m)


STATS = dict(calls=0, ref=0)


def causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
    B, C, T = hidden_states.shape; STATS['calls'] += 1
    if STATS['calls'] == 1: print('[conv126] first call', tuple(hidden_states.shape), tuple(conv_state.shape), tuple(weight.shape), hidden_states.dtype, conv_state.dtype, bias is None, activation, flush=True)
    if T != 1 or bias is not None or conv_state.shape[-1] not in (3, 4) or weight.shape[-1] != 4 or hidden_states.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 \
            or activation not in (None, 'silu') or conv_state.dtype != torch.bfloat16:
        STATS['ref'] += 1
        return _ref(hidden_states, conv_state, weight, bias, activation)
    out = torch.empty(B, C, 1, dtype=torch.bfloat16, device=hidden_states.device)
    _conv_upd[(B, triton.cdiv(C, 1024))](hidden_states, conv_state, weight, out, C, hidden_states.stride(0), hidden_states.stride(1), conv_state.stride(0), conv_state.stride(1),
                                         conv_state.stride(2), weight.stride(0), weight.stride(1), out.stride(0), out.stride(1), BC=1024, FMA=FMA, ACT=activation == 'silu', SL=conv_state.shape[-1], num_warps=4)
    return out


def _ref(hidden_states, conv_state, weight, bias=None, activation=None):
    import torch.nn.functional as F
    _, hs, sl = hidden_states.shape; st = conv_state.shape[-1]
    h = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype); conv_state.copy_(h[:, :, -st:])
    out = F.conv1d(h, weight.unsqueeze(1), bias, padding=0, groups=hs)[:, :, -sl:]
    if activation == 'silu': out = torch.nn.functional.silu(out)
    return out.to(hidden_states.dtype)


if os.environ.get('E126_CONV', '1') == '1':
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    M.causal_conv1d_update = causal_conv1d_update

if __name__ == '__main__' and sys.argv[1:] == ['test']:
    torch.manual_seed(0); dev = 'cuda'; res = {}
    for fma in (True, False):
        globals()['FMA'] = fma; bad = tot = badst = 0
        for B, C, SLN in ((512, 8192, 4), (7, 6144, 4), (64, 10240, 4), (64, 8192, 3)):
            for scale in (0.3, 1.0, 4.0):
                x = (torch.randn(B, C, 1, device=dev) * scale).bfloat16(); s = (torch.randn(B, C, SLN, device=dev) * scale).bfloat16(); w = (torch.randn(C, 4, device=dev) * 0.5).bfloat16()
                s1 = s.clone(); s2 = s.clone()
                o1 = _ref(x, s1, w, None, 'silu'); o2 = causal_conv1d_update(x, s2, w, None, 'silu')
                bad += int((o1 != o2).sum()); tot += o1.numel(); badst += int((s1 != s2).sum())
        res[f'fma={fma}'] = dict(out_differ=bad, of=tot, state_differ=badst)
    print(res)
