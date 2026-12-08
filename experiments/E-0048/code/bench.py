"""E-0048 efficiency: (a) decode-attention kernel times per layer call, old (kivi_gemv path as in forward_for_kivi_gemv)
vs new (packed_decode_forward), synthetic cache at --lengths; (b) end-to-end prefill + 64-step greedy decode per arm
(fake / old / new) with tokens/s and peak memory at --e2e-lengths (json_kv prompt, Llama-3.1-8B by default).
  python3 -u bench.py --out <dir> [--model llama] [--lengths 16384,32768,65536,131072] [--e2e-lengths 16384]
         [--e2e-arms fake,old,new] [--configs b2_g128_s0_t0,b4_g128_s0_t0]"""
import argparse, gc, json, math, os, sys, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True); ap.add_argument('--model', default='llama')
ap.add_argument('--lengths', default='16384,32768,65536,131072'); ap.add_argument('--e2e-lengths', default='16384')
ap.add_argument('--e2e-arms', default='fake,old,new'); ap.add_argument('--configs', default='b2_g128_s0_t0,b4_g128_s0_t0')
ap.add_argument('--steps', type=int, default=64); ap.add_argument('--skip-micro', action='store_true')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device('cuda:0')
OUT = open(os.path.join(a.out, 'bench.jsonl'), 'a')
ENV = C.env_info()


def emit(r):
    r.update(gpu=ENV['gpu'], host=ENV['host'])
    OUT.write(json.dumps(r) + '\n'); OUT.flush(); print('[bench] ' + json.dumps(r), flush=True)


def timeit(fn, n=30, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]


# (a) micro ------------------------------------------------------------------------------------------------------------
if not a.skip_micro:
    import model.kivi_utils as KU
    from model.KIVICache import KIVICacheConfig
    from model.tf5.caches import TF5KIVIDynamicCache
    nkv, R, D = 8, 4, 128
    for cfg in a.configs.split(','):
        d = C.parse_cfg(cfg)
        for L in [int(x) for x in a.lengths.split(',')]:
            kc = KIVICacheConfig(k_bits=[d['bits']], v_bits=[d['bits']], k_group_size=[d['group']], v_group_size=[d['group']],
                                 k_quant_scheme='channel', v_quant_scheme='token', residual_length=128, packing=True, sink=0)
            kc.enable_think = False; kc.k_pruning_dim = [0]; kc.v_pruning_dim = [0]
            cfgobj = types.SimpleNamespace(kivi_config=kc)
            mod = types.SimpleNamespace(layer_idx=0, num_key_value_groups=R, config=cfgobj)
            K = torch.randn(1, nkv, L, D, device=dev, dtype=torch.bfloat16) * 4
            V = torch.randn(1, nkv, L, D, device=dev, dtype=torch.bfloat16)
            q = torch.randn(1, nkv * R, 1, D, device=dev, dtype=torch.bfloat16)
            res = {}
            for arm in ('old', 'new'):
                c = TF5KIVIDynamicCache(kc) if arm == 'old' else C.KP.PackedKIVICache(kc)
                c.update(K.clone(), V.clone(), 0, {})
                c.update(K[:, :, -1:].clone(), V[:, :, -1:].clone(), 0, {})  # one decode token in the residual
                c.lazy_update = lambda li: None  # time attention only
                if arm == 'old':
                    fn = lambda: C.KP.ORIG_FORWARD(mod, q, None, None, None, scaling=1 / math.sqrt(D), past_key_value=c) \
                        if C.KP.ORIG_FORWARD is not None else KU.forward_for_kivi_gemv(mod, q, None, None, None, scaling=1 / math.sqrt(D), past_key_value=c)  # noqa: E731
                else:
                    fn = lambda: C.KP.packed_decode_forward(mod, q, None, None, None, scaling=1 / math.sqrt(D), past_key_value=c)  # noqa: E731
                try:
                    torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
                    res[arm] = timeit(fn)
                    res[arm + '_transient_MiB'] = (torch.cuda.max_memory_allocated() - m0) / 2 ** 20
                except Exception as e:  # noqa: BLE001
                    res[arm] = None; res[arm + '_error'] = repr(e)[:300]
                del c
                gc.collect(); torch.cuda.empty_cache()
            emit(dict(kind='micro_attn_ms', config=cfg, L=L, nkv=nkv, R=R, D=D, **res,
                      speedup=(res['old'] / res['new']) if res.get('old') and res.get('new') else None))
            del K, V
            torch.cuda.empty_cache()

# (b) end-to-end -------------------------------------------------------------------------------------------------------
if a.e2e_lengths:
    M, tok, mpath = C.load(a.model)
    C.convert(M, tok, a.model)
    wGiB = torch.cuda.memory_allocated() / 2 ** 30
    for cfg in a.configs.split(','):
        for L in [int(x) for x in a.e2e_lengths.split(',')]:
            ids, ans = C.json_kv_prompt(tok, L - a.steps, 0)
            x = torch.tensor([ids], device=dev)
            for arm in a.e2e_arms.split(','):
                r = dict(kind='e2e', model=a.model, config=cfg, L=L, arm=arm, weights_GiB=wGiB)
                try:
                    C.set_cfg(M, cfg, arm)
                    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    cache = C.make_cache(M, arm)
                    t0 = time.time()
                    o = M(x, cache=cache, use_cache=True, logits_to_keep=1)
                    torch.cuda.synchronize(); t1 = time.time()
                    r['prefill_peak_GiB'] = torch.cuda.max_memory_allocated() / 2 ** 30
                    r['after_prefill_GiB'] = torch.cuda.memory_allocated() / 2 ** 30
                    torch.cuda.reset_peak_memory_stats()
                    t = int(o.logits[0, -1].argmax()); gen = [t]
                    ts = []
                    for s in range(a.steps - 1):
                        torch.cuda.synchronize(); ss = time.time()
                        o = M(torch.tensor([[t]], device=dev), cache=cache, use_cache=True)
                        t = int(o.logits[0, -1].argmax()); gen.append(t)
                        ts.append(time.time() - ss)
                    torch.cuda.synchronize(); t2 = time.time()
                    ts_s = sorted(ts[3:])
                    r.update(prefill_s=t1 - t0, decode_s=t2 - t1, tok_per_s=(a.steps - 1) / (t2 - t1),
                             step_ms_median=1000 * ts_s[len(ts_s) // 2], decode_peak_GiB=torch.cuda.max_memory_allocated() / 2 ** 30,
                             text=tok.decode(gen)[:200], exact=ans in tok.decode(gen), error=None)
                    del o, cache
                except Exception as e:  # noqa: BLE001
                    r.update(error=repr(e)[:500], peak_GiB=torch.cuda.max_memory_allocated() / 2 ** 30)
                    gc.collect(); torch.cuda.empty_cache()
                emit(r)
print('[bench] done', flush=True)
