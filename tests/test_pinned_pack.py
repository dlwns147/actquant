"""GPU check of quant/awq_table.pinned_pack (2026-10-02): the FP16 master of AWQTableModel pinned tensor by tensor
cost ~2x its size (the caching host allocator rounds each pinned allocation up to a power of two); packing into 1 GB
pinned bins must (1) hold bit-identical values, (2) be pinned (non_blocking H2D restore), (3) cut the pinned shared
memory to ~1.05x. Uses Qwen2.5-7B layer shapes with random bf16 values; each method runs in its own process so the
RssShmem reading is clean.   python tests/test_pinned_pack.py"""
import os, sys, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def shapes(n_layers=28, h=3584, kv=512, ff=18944):
    return {'self_attn.q_proj.weight': (h, h), 'self_attn.q_proj.bias': (h,), 'self_attn.k_proj.weight': (kv, h),
            'self_attn.k_proj.bias': (kv,), 'self_attn.v_proj.weight': (kv, h), 'self_attn.v_proj.bias': (kv,),
            'self_attn.o_proj.weight': (h, h), 'mlp.gate_proj.weight': (ff, h), 'mlp.up_proj.weight': (ff, h),
            'mlp.down_proj.weight': (h, ff), 'input_layernorm.weight': (h,), 'post_attention_layernorm.weight': (h,)}, n_layers


def shmem_gb():
    return int(next(l for l in open('/proc/self/status') if l.startswith('RssShmem')).split()[1]) / 2 ** 20


def run(method):
    import torch
    from quant.pinned import pinned_pack
    sh, n = shapes(); g = torch.Generator(device='cuda').manual_seed(0)
    sds = [{k: torch.randn(s, generator=g, device='cuda', dtype=torch.bfloat16) for k, s in sh.items()} for _ in range(n)]
    raw = sum(v.numel() * v.element_size() for sd in sds for v in sd.values()) / 2 ** 30
    s0, t0 = shmem_gb(), time.time()
    if method == 'old':
        m = [{k: v.detach().to('cpu', copy=True).pin_memory() for k, v in sd.items()} for sd in sds]
    else:
        m = pinned_pack(sds)
    t1 = time.time(); s1 = shmem_gb()
    ok = all(m[i][k].is_pinned() for i in range(n) for k in m[i])
    eq = all(torch.equal(m[i][k].to('cuda'), sds[i][k]) for i in range(n) for k in m[i])
    tgt = [{k: torch.empty_like(v) for k, v in sd.items()} for sd in sds[:4]]
    torch.cuda.synchronize(); t2 = time.time()
    for _ in range(5):                                       # the per-build restore of 4 layers, non_blocking
        for sd, mm in zip(tgt, m[:4]):
            for k, v in mm.items(): sd[k].copy_(v, non_blocking=True)
    torch.cuda.synchronize(); t3 = time.time()
    eq2 = all(torch.equal(tgt[i][k], sds[i][k]) for i in range(4) for k in tgt[i])
    print(f'[{method}] master {raw:.2f} GB -> pinned shmem {s1 - s0:.2f} GB ({(s1 - s0) / raw:.2f}x), pack {t1 - t0:.1f}s, '
          f'pinned {ok}, identical {eq}, restore identical {eq2}, restore 4 layers {(t3 - t2) / 5 * 1000:.0f} ms', flush=True)
    assert ok and eq and eq2


if __name__ == '__main__':
    if len(sys.argv) > 1:
        run(sys.argv[1])
    else:
        for meth in ('old', 'new'):
            subprocess.run([sys.executable, __file__, meth], check=True)
        print('[test] OK', flush=True)
