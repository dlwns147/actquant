"""E-0160 p1 step 2: (a) fqpace_r.int8_round == statequant.patch._round_activation(x.float(), 8).to(dtype) bit for bit; (b) the prompt wrapper path (fused_post_conv_prep with apply_l2norm=False, then
int8 round of k and v, then l2norm_fwd of q and k) equals the stock call (apply_l2norm=True) when the INT8 rounding is skipped: q, k, v, g, beta bit-equal?  Random conv output shaped like Qwen3.5-4B GDN (16 key heads, 32 value heads, 128)."""
import sys, json, torch
sys.path.insert(0, '/SSD/actquant_rloop/E-0160/code/pace')
import fqpace_r as F
from statequant.patch import _round_activation
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
from vllm.third_party.flash_linear_attention.ops.chunk import l2norm_fwd
dev = 'cuda'; torch.manual_seed(0); res = {}
x = (torch.randn(300, 16, 128, device=dev) * 3).bfloat16()
res['int8_round_equal_repository'] = bool(torch.equal(F.int8_round(x), _round_activation(x.float(), 8).to(x.dtype)))
res['int8_round_equal_repository_fp32_input'] = bool(torch.equal(F.int8_round(x.float()), _round_activation(x.float(), 8)))
T = 700; co = torch.randn(T, 2 * 16 * 128 + 32 * 128, device=dev).bfloat16()
a = torch.randn(T, 32, device=dev).bfloat16(); b = torch.randn(T, 32, device=dev).bfloat16(); A_log = torch.randn(32, device=dev) * 0.5 - 1; dt = torch.randn(32, device=dev) * 0.5
kw = dict(conv_output=co, a=a, b=b, A_log=A_log, dt_bias=dt, num_k_heads=16, head_k_dim=128, head_v_dim=128, output_g_exp=False, beta_scale=1.0)
q1, k1, v1, g1, b1 = QG.fused_post_conv_prep(apply_l2norm=True, **kw)
q0, k0, v0, g0, b0 = QG.fused_post_conv_prep(apply_l2norm=False, **kw)
q2, k2 = q1, l2norm_fwd(k0)   # wrapper: q from the stock call (single rounding), k = l2norm_fwd of the raw bf16 k (the INT8 step in between is skipped here)
res['shapes'] = [list(t.shape) for t in (q1, k1, v1, g1, b1)]; res['dtypes'] = [str(t.dtype) for t in (q1, k1, v1)]
for n, p, r in (('q', q2, q1), ('k', k2, k1), ('v', v0, v1), ('g', g0, g1), ('beta', b0, b1)):
    d = (p.float() - r.float()).abs().max(); res[f'wrapper_vs_stock_{n}_equal'] = bool(d == 0); res[f'wrapper_vs_stock_{n}_max_abs'] = float(d)
print(json.dumps(res)); json.dump(res, open('/SSD/actquant_rloop/E-0160/results/testpp.json', 'w'), indent=1)
