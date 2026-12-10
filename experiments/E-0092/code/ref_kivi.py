"""E-0092 unit-test reference (project env, cwd = search_tf5): random K / V streams through the project KIVIFakeCache
(TF5KIVIFakeCache, sink 8, residual 128, Hadamard kv_rotation enabled) with prefill + per-token update / lazy_update.
Writes inputs + final [quant | full] K / V per request to <out>."""
import sys, os, torch
sys.path.insert(0, os.getcwd())
from model.kv_rotation import enable_kv_rotation
enable_kv_rotation(parts='kv')
import model.KIVICache as KC
from model.tf5.caches import TF5KIVIFakeCache
assert KC.fake_quant.__name__ == '_rotated_fake_quant'
out = sys.argv[1]
LAY = [dict(k=(2, 32), v=(2, 32)), dict(k=(3, 64), v=(3, 64)), dict(k=(4, 128), v=(4, 128)), dict(k=(16, 128), v=(2, 128))]
REQ = dict(A=(300, 400), B=(128, 400), C=(5, 300))         # prompt length, decode tokens
g = torch.Generator().manual_seed(92)
res = dict(layers=LAY, req=REQ, data={}, ref={})
for name, (n0, nd) in REQ.items():
    N = n0 + nd; L = len(LAY)
    K = torch.randn(L, 8, N, 128, generator=g); V = torch.randn(L, 8, N, 128, generator=g)
    K[:, :, :, [3, 77, 100]] *= 12; K += torch.randn(L, 8, 1, 128, generator=g) * 3     # outlier channels, channel offsets
    K, V = K.to(torch.bfloat16).cuda(), V.to(torch.bfloat16).cuda()
    cfg = KC.KIVICacheConfig(k_bits=[x['k'][0] for x in LAY], v_bits=[x['v'][0] for x in LAY], k_group_size=[x['k'][1] for x in LAY],
                             v_group_size=[x['v'][1] for x in LAY], k_quant_scheme='channel', v_quant_scheme='token', residual_length=128, sink=8)
    c = TF5KIVIFakeCache(cfg)
    for l in range(L):
        c.update(K[l:l + 1, :, :n0], V[l:l + 1, :, :n0], l)
    for t in range(n0, N):
        for l in range(L):
            c.update(K[l:l + 1, :, t:t + 1], V[l:l + 1, :, t:t + 1], l); c.lazy_update(l)
    cat = lambda a, b: a if b is None else (b if a is None else torch.cat([a, b], 2))
    rk = torch.stack([cat(c.key_states_quant_trans_cache[l], c.key_states_full_cache[l])[0] for l in range(L)])
    rv = torch.stack([cat(c.value_states_quant_cache[l], c.value_states_full_cache[l])[0] for l in range(L)])
    assert rk.shape == K.shape and rv.shape == V.shape
    # 16-bit layers: the project cache still runs fake_quant with bits=16 (max_int 65535); record how far it is from identity
    res['data'][name] = dict(K=K.cpu(), V=V.cpu()); res['ref'][name] = dict(K=rk.cpu(), V=rv.cpu())
    print(name, 'K changed frac', (rk != K).float().mean().item(), 'V changed frac', (rv != V).float().mean().item(), flush=True)
torch.save(res, out)
print('saved', out)
