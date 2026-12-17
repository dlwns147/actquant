import os, sys, torch
os.environ['TRITON_F32_DEFAULT'] = 'ieee'; os.environ['P69_DTYPE'] = 'float32'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p69_gdn32; m = p69_gdn32.load()
torch.manual_seed(0); dev = 'cuda'; N = 3; lens = [128, 128, 64]; T = sum(lens); Hk, Hv, K, V = 16, 32, 128, 128
def mk(*s, dt=torch.float32): return torch.randn(*s, device=dev, dtype=dt)
q = torch.nn.functional.normalize(mk(1, T, Hk, K), dim=-1); k = torch.nn.functional.normalize(mk(1, T, Hk, K), dim=-1); v = mk(1, T, Hv, V)
g = -torch.rand(1, T, Hv, device=dev) * 0.5; beta = torch.rand(1, T, Hv, device=dev).sigmoid(); h0 = mk(N, Hv, V, K) * 0.1
cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=dev, dtype=torch.int32)
o, hf = m.chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, initial_state=h0, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=False)
# float64 exact recurrence
q64, k64, v64, g64, b64, S = [x.double() for x in (q, k, v, g, beta, h0)]; S = S.clone(); sc = K ** -0.5; ro = torch.zeros(1, T, Hv, V, device=dev, dtype=torch.float64)
for n in range(N):
    for t in range(cu[n].item(), cu[n + 1].item()):
        kt = k64[0, t].repeat_interleave(Hv // Hk, 0); qt = q64[0, t].repeat_interleave(Hv // Hk, 0)
        S[n] *= g64[0, t].exp()[:, None, None]; pred = torch.einsum('hvk,hk->hv', S[n], kt); u = b64[0, t][:, None] * (v64[0, t] - pred)
        S[n] += u[:, :, None] * kt[:, None, :]; ro[0, t] = torch.einsum('hvk,hk->hv', S[n], qt) * sc
print('o dtype', o.dtype, 'max|o-ref|', (o.double() - ro).abs().max().item(), 'rel', ((o.double() - ro).norm() / ro.norm()).item())
print('state max|d|', (hf.double() - S).abs().max().item(), 'rel', ((hf.double() - S).norm() / S.norm()).item())
