"""E-0160 p1 step 2: vLLM's prompt kernel (FLA chunk_gated_delta_rule as called in qwen_gdn_linear_attn) on one sequence whole vs cut into pieces of 256 tokens with the fp32 state carried:
final-state and output relative differences (no rounding anywhere), for prompt lengths 980 / 997 / 600 / 256 / 255 / 1700 and random q/k/v/g/beta shaped like the model (16 heads, d 128)."""
import json, torch, sys
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
f = QG.fla_chunk_gated_delta_rule
dev = 'cuda'; torch.manual_seed(0); H, D = 16, 128; out = []
for T in (255, 256, 600, 980, 997, 1700):
    q = torch.randn(1, T, H, D, device=dev); k = torch.randn(1, T, H, D, device=dev)
    q = (q / q.norm(dim=-1, keepdim=True)).bfloat16(); k = (k / k.norm(dim=-1, keepdim=True)).bfloat16(); v = (torch.randn(1, T, H, D, device=dev) * 0.5).bfloat16()
    g = -(torch.rand(1, T, H, device=dev) * 0.3); beta = torch.rand(1, T, H, device=dev).sigmoid()
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    o1, s1 = f(q=q, k=k, v=v, g=g, beta=beta, initial_state=torch.zeros(1, H, D, D, device=dev), output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=False)
    s = torch.zeros(1, H, D, D, device=dev); os_ = []
    for a in range(0, T, 256):
        b = min(T, a + 256); cu2 = torch.tensor([0, b - a], dtype=torch.int32, device=dev)
        o2, s = f(q=q[:, a:b], k=k[:, a:b], v=v[:, a:b], g=g[:, a:b], beta=beta[:, a:b], initial_state=s, output_final_state=True, cu_seqlens=cu2, use_qk_l2norm_in_kernel=False)
        os_.append(o2)
    o2 = torch.cat(os_, 1)
    rs = float((s - s1).abs().amax() / s1.abs().amax()); ro = float((o2.float() - o1.float()).abs().amax() / o1.float().abs().amax())
    out.append(dict(T=T, pieces=-(-T // 256), state_max_rel=rs, out_max_rel=ro, state_rel_per_head_max=float(((s - s1).abs().flatten(2).amax(-1) / s1.abs().flatten(2).amax(-1)).max())))
    print(json.dumps(out[-1]), flush=True)
json.dump(out, open('/SSD/actquant_rloop/E-0160/results/chunkop.json', 'w'), indent=1)
