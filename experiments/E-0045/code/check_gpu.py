"""E-0045 (A): per-GPU-type check of the new image (actquant:tf5-261207).
Records versions / driver / device, runs a bf16 matmul and SDPA against fp32 references, the KIVI packed-GEMV CUDA extension
(kivi_gemv.gemv_forward_cuda, gemv_forward_cuda_outer_dim) and the KIVI Triton kernels (quantize+pack, bmm on packed keys)
against dequantized references, and import checks of the transformers 5.x Qwen3 / Llama modules.
Usage: python3 -u check_gpu.py <out.json>       (cwd: search_tf5; quant/kivi_utils is put on sys.path)
Exit code 0 iff every required check passes (torch.cuda, bf16 matmul, sdpa, kivi CUDA gemv, kivi Triton)."""
import json, os, subprocess, sys, time, traceback
os.environ.setdefault("USE_HUB_KERNELS", "0")  # tf5: no hub kernelize() (offline; keeps 4.x numerics)
import torch

T0 = time.time()
OUT = sys.argv[1]
TREE = '/NAS/SJ/actquant/search_tf5'
sys.path.append(os.path.join(TREE, "quant/kivi_utils"))   # appended: site-packages kivi_gemv (new build) must win over the old cpython-311 .so in the tree
R = {'checks': {}, 'required': ['torch_cuda', 'bf16_matmul', 'sdpa', 'kivi_cuda_gemv', 'kivi_cuda_gemv_outer', 'kivi_triton_pack', 'kivi_triton_bmm']}


def check(name, fn):
    try:
        info = fn(); ok = bool(info.pop('ok', True))
        R['checks'][name] = {'ok': ok, **info}
    except Exception as e:
        R['checks'][name] = {'ok': False, 'error': f'{type(e).__name__}: {str(e)[:600]}', 'tb': traceback.format_exc()[-1500:]}
    print(name, json.dumps(R['checks'][name])[:800], flush=True)


def relerr(a, b):
    return float((a.float() - b.float()).norm() / (b.float().norm() + 1e-12))


def env():
    import importlib
    v = {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version()}
    for m in ('transformers', 'huggingface_hub', 'tokenizers', 'accelerate', 'datasets', 'hqq', 'pymoo', 'triton', 'numpy', 'lm_eval', 'kivi_gemv'):
        try:
            mod = importlib.import_module(m); v[m] = getattr(mod, '__version__', getattr(mod, '__file__', '?'))
        except Exception as e:
            v[m] = f'import failed: {type(e).__name__}: {str(e)[:200]}'
    try:
        v['nvidia_smi'] = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                                         capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:
        v['nvidia_smi'] = f'failed: {e}'
    return v


def torch_cuda():
    cap = torch.cuda.get_device_capability(0); arch = torch.cuda.get_arch_list(); sm = f'sm_{cap[0]}{cap[1]}'
    return {'ok': torch.cuda.is_available() and sm in arch, 'device': torch.cuda.get_device_name(0), 'capability': sm, 'arch_list': arch,
            'n_devices': torch.cuda.device_count(), 'free_total_gib': [round(x / 2 ** 30, 1) for x in torch.cuda.mem_get_info()]}


def bf16_matmul():
    g = torch.Generator(device='cuda').manual_seed(0)
    x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16, generator=g)
    y = x @ x; ref = x.float() @ x.float(); torch.cuda.synchronize(); e = relerr(y, ref)
    return {'ok': e < 1e-2 and torch.isfinite(y).all().item(), 'rel_err_vs_fp32': e}


def sdpa():
    g = torch.Generator(device='cuda').manual_seed(0)
    q, k, v = (torch.randn(1, 32, 1024, 128, device='cuda', dtype=torch.bfloat16, generator=g) for _ in range(3))
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    m = torch.triu(torch.ones(1024, 1024, device='cuda', dtype=torch.bool), 1)
    s = (q.float() @ k.float().transpose(-1, -2)) / 128 ** 0.5; s.masked_fill_(m, float('-inf'))
    ref = s.softmax(-1) @ v.float(); torch.cuda.synchronize(); e = relerr(o, ref)
    return {'ok': e < 2e-2, 'rel_err_vs_fp32': e}


def _quant(w, bits, gs, dim):
    """min-max asymmetric quantization of w along `dim` in groups of gs (as gemv.py's tests). Returns int codes, scale, mn (group dims)."""
    w = w.movedim(dim, -1); sh = w.shape
    wg = w.reshape(*sh[:-1], sh[-1] // gs, gs)
    mx, mn = wg.max(-1)[0], wg.min(-1)[0]; scale = (mx - mn) / (2 ** bits - 1)
    q = ((wg - mn.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp_(0, 2 ** bits - 1).round_().to(torch.int32)
    deq = (q.half() * scale.unsqueeze(-1) + mn.unsqueeze(-1)).reshape(sh).movedim(-1, dim)
    return q.reshape(sh).movedim(-1, dim).contiguous(), scale, mn, deq


def kivi_cuda_gemv():
    import kivi_gemv
    from new_pack import pack_tensor
    torch.manual_seed(0); B, IC, OC, GS, BIT = 8, 1024, 128, 64, 4  # IC=1024: 768 is outside the legacy g64 kernel contract (E-0046)
    inp = torch.randn(B, IC, device='cuda', dtype=torch.float16); w = torch.randn(OC, IC, device='cuda', dtype=torch.float16)
    q, scale, mn, deq = _quant(w, BIT, GS, 1)
    out = kivi_gemv.gemv_forward_cuda(inp, pack_tensor(q, BIT, 1), scale, mn, BIT, GS); torch.cuda.synchronize()
    e = relerr(out, inp.float() @ deq.float().T)
    return {'ok': e < 1e-2 and torch.isfinite(out).all().item(), 'rel_err_vs_dequant_ref': e, 'bits': BIT, 'group': GS, 'so': kivi_gemv.__file__}


def kivi_cuda_gemv_outer():
    import kivi_gemv
    from new_pack import pack_tensor
    torch.manual_seed(0); B, nh, IC, OC, GS = 2, 8, 512, 128, 32; fb = B * nh; res = {}
    inp = torch.randn(fb, 1, IC, device='cuda', dtype=torch.float16); w = torch.randn(fb, IC, OC, device='cuda', dtype=torch.float16)
    ok = True
    for BIT in (2, 4):
        q, scale, mn, deq = _quant(w, BIT, GS, 2)            # groups along OC (outer dim), as gemv.py's mha test
        qw = pack_tensor(q, BIT, 2).transpose(1, 2).contiguous()
        out = kivi_gemv.gemv_forward_cuda_outer_dim(inp, qw, scale.transpose(1, 2).contiguous(), mn.transpose(1, 2).contiguous(), BIT, GS, nh, nh)
        torch.cuda.synchronize(); e = relerr(out, inp.float() @ deq.float()); res[f'rel_err_bit{BIT}'] = e
        ok &= e < 1e-2 and torch.isfinite(out).all().item()
    return {'ok': ok, **res}


def _deq_last(code, scale, mn, gs, bits):
    from new_pack import unpack_tensor
    d = unpack_tensor(code, bits, 3).to(scale.dtype); sh = d.shape
    return (d.view(*sh[:-1], sh[-1] // gs, gs) * scale.unsqueeze(-1) + mn.unsqueeze(-1)).view(sh)


def kivi_triton_pack():
    from new_pack import triton_quantize_and_pack_along_last_dim, quant_and_pack_vcache
    torch.manual_seed(0); v = torch.randn(2, 8, 256, 128, device='cuda', dtype=torch.float16); res = {}; ok = True
    for bits in (2, 4, 8):
        code, scale, mn = triton_quantize_and_pack_along_last_dim(v.clone(), 64, bits)
        d_tr = _deq_last(code, scale, mn, 64, bits)
        code_t, scale_t, mn_t = quant_and_pack_vcache(v.clone(), 64, bits)
        same = float((code == code_t).float().mean()); e = relerr(d_tr, v); res[f'bit{bits}'] = {'code_agree_torch': same, 'dequant_rel_err': e}
        ok &= same > 0.999 and not d_tr.isnan().any().item()
    return {'ok': ok, **res}


def kivi_triton_bmm():
    from new_pack import triton_quantize_and_pack_along_last_dim
    from matmul import triton_bmm_fA_qB_outer
    torch.manual_seed(0); B, nh, M, K, N, GS = 1, 8, 1, 128, 1024, 64; res = {}; ok = True
    a = torch.randn(B, nh, M, K, device='cuda', dtype=torch.float16); kt = torch.randn(B, nh, K, N, device='cuda', dtype=torch.float16)
    for bits in (2, 4):
        code, scale, mn = triton_quantize_and_pack_along_last_dim(kt.clone(), GS, bits)
        deq = _deq_last(code, scale, mn, GS, bits)
        out = triton_bmm_fA_qB_outer(GS, a, code, scale, mn, bits); torch.cuda.synchronize()
        e = relerr(out, a.float() @ deq.float()); res[f'rel_err_bit{bits}'] = e; ok &= e < 1e-2
    return {'ok': ok, **res}


def tf5_imports():
    import transformers
    from transformers.models.qwen3 import modeling_qwen3
    from transformers.models.llama import modeling_llama
    from transformers import cache_utils
    return {'transformers': transformers.__version__, 'has_DynamicLayer': hasattr(cache_utils, 'DynamicLayer'),
            'attn_functions': sorted(getattr(transformers.modeling_utils, 'ALL_ATTENTION_FUNCTIONS', {}).keys()) if hasattr(transformers, 'modeling_utils') else None}


R['env'] = env(); print('env', json.dumps(R['env']), flush=True)
for n, f in [('torch_cuda', torch_cuda), ('bf16_matmul', bf16_matmul), ('sdpa', sdpa), ('kivi_cuda_gemv', kivi_cuda_gemv),
             ('kivi_cuda_gemv_outer', kivi_cuda_gemv_outer), ('kivi_triton_pack', kivi_triton_pack), ('kivi_triton_bmm', kivi_triton_bmm),
             ('tf5_imports', tf5_imports)]:
    check(n, f)
R['pass'] = all(R['checks'].get(n, {}).get('ok') for n in R['required'])
R['seconds'] = round(time.time() - T0, 1)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(R, open(OUT, 'w'), indent=1)
print('PASS' if R['pass'] else 'FAIL', [n for n in R['required'] if not R['checks'].get(n, {}).get('ok')], flush=True)
sys.exit(0 if R['pass'] else 1)
