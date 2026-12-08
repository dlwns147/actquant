"""GPU / image compatibility smoke test (2026-10-31: RTXPro6000 partition, Blackwell sm_120, with image actquant:260518).
    sbatch ... sbatch/actquant/awq_table.sh script "tests/gpu_smoke.py" <model>"""
import torch, importlib
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'device', torch.cuda.get_device_name(0), 'capability', torch.cuda.get_device_capability(0))
print('arch list', torch.cuda.get_arch_list())
x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16); y = x @ x; torch.cuda.synchronize(); print('bf16 matmul ok', float(y.float().abs().mean()))
q = torch.randn(1, 32, 1024, 128, device='cuda', dtype=torch.bfloat16)
o = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True); torch.cuda.synchronize(); print('sdpa ok', float(o.float().abs().mean()))
for mod in ('transformers', 'hqq', 'fast_hadamard_transform', 'flash_attn', 'vllm'):
    try: m = importlib.import_module(mod); print(mod, getattr(m, '__version__', '?'))
    except Exception as e: print(mod, 'import failed:', type(e).__name__, str(e)[:120])
try:
    import fast_hadamard_transform as fht
    z = fht.hadamard_transform(torch.randn(8, 128, device='cuda', dtype=torch.float16), scale=128 ** -0.5); torch.cuda.synchronize(); print('hadamard kernel ok', float(z.float().abs().mean()))
except Exception as e: print('hadamard kernel failed:', type(e).__name__, str(e)[:160])
print('free / total GiB', [round(v / 2 ** 30, 1) for v in torch.cuda.mem_get_info()])
