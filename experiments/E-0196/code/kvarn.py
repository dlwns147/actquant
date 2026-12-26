"""step 16: KVarN 2/2 bit (arXiv 2606.03458) for drv.put. Input is already in the Hadamard basis, as theirs. The balancing loop follows variance_normalize_batched and the rounding
kvarn_store_tile_{k,v}_batch_from_sinkhorn of github.com/huawei-csl/KVarN (Apache-2.0, vllm/model_executor/layers/quantization/kvarn/sinkhorn.py, vllm/v1/attention/ops/kvarn_store.py): 16 rounds,
one tile = one head x 128 tokens x all D channels; K rows = channels, V rows = tokens; one asymmetric min / max a row; scales and zero kept in fp16.
bits an element at D = 256: K 2 + (2 x 256 + 128) x 16 / 32768 = 2.31, V 2 + (2 x 128 + 256) x 16 / 32768 = 2.25 (ours 2.25 / 2.25), plus the first 128 tokens exact."""
import torch, zlib


def imb(t): c, r = t.std(-2), t.std(-1); return c.amax(-1) / c.amin(-1).clamp_min(1e-8) + r.amax(-1) / r.amin(-1).clamp_min(1e-8)


def varn(m, rounds=16):
    N, R, C = m.shape; lc, lr = m.new_zeros(N, 1, C), m.new_zeros(N, R, 1); cur = m; best = imb(cur); sc, sr = lc.exp(), lr.exp()
    for _ in range(rounds):
        lc = (lc + cur.std(1, keepdim=True).clamp(1e-3, 1e3).log()).clip(-.3, 10.); cur = m / lc.exp() / lr.exp()
        lr = (lr + cur.std(2, keepdim=True).clamp(1e-3, 1e3).log()).clip(-.3, 10.); cur = m / lc.exp() / lr.exp()
        i = imb(cur); b = i <= best; k = b.view(N, 1, 1); sc = torch.where(k, lc.exp(), sc); sr = torch.where(k, lr.exp(), sr); best = torch.where(b, i, best)
    return m / sc / sr, sc, sr


def codec(X, role, bits=2):
    """X [heads, n, D], n a multiple of 128 -> decoded values, same shape"""
    h, n, D = X.shape; t = X.float().reshape(-1, 128, D); t = t.transpose(1, 2) if role == 'K' else t; b, sc, sr = varn(t); lo, hi = b.amin(2, keepdim=True), b.amax(2, keepdim=True)
    s = ((hi - lo) / (2 ** bits - 1)).clamp_min(1e-10); q = ((b - lo) / s).round().clamp(0, 2 ** bits - 1); f = lambda z: z.half().float(); y = (q * f(sr * s) + f(sr * lo)) * f(sc)
    return (y.transpose(1, 2) if role == 'K' else y).reshape(h, n, D).to(X.dtype)


def feedback(X, role='V', bits=2):
    """step 29: values on KVarN's own grid (same scales, same bytes), but each token takes over the rounding error left by the tokens before it in the block, channel by channel: the error of the block SUM stays within about half a step. carried error limited to one step of the token's grid (clamped codes)"""
    assert role == 'V'; h, n, D = X.shape; b, sc, sr = varn(X.float().reshape(-1, 128, D)); lo, hi = b.amin(2, keepdim=True), b.amax(2, keepdim=True); s = ((hi - lo) / (2 ** bits - 1)).clamp_min(1e-10); f = lambda z: z.half().float(); st, of, x = f(sr * s), f(sr * lo), b * sr; r = torch.zeros_like(x[:, 0]); Y = []
    for t in range(128): u = x[:, t] + r; q = ((u - of[:, t]) / st[:, t].clamp_min(1e-10)).round().clamp(0, 2 ** bits - 1); y = q * st[:, t] + of[:, t]; r = torch.minimum(torch.maximum(u - y, -st[:, t]), st[:, t]); Y.append(y)
    return (torch.stack(Y, 1) * f(sc)).reshape(h, n, D).to(X.dtype)


H = {}; GEN = [None]; ONE = {}
def signed(X, role, bits=2, key=None, keys=None):
    """step 18: KVarN after a random sign pattern of the channels, one a block, before the Hadamard rotation (input and output in the engine's rotated basis: X H d H = the raw values with signs, rotated)"""
    h, n, D = X.shape
    if GEN[0] is None: GEN[0] = torch.Generator(device=X.device).manual_seed(5718)
    if D not in H:
        m = torch.ones(1, 1, device=X.device)
        while m.shape[0] < D: m = torch.cat([torch.cat([m, m], 1), torch.cat([m, -m], 1)])
        assert m.shape[0] == D; H[D] = m / D ** .5
    if keys is not None:      # E-0196 (partner p1): the pattern belongs to the logical block (question, seed, layer, role, first position), the same in every arm and replay
        assert len(keys) == n // 128; d = torch.stack([torch.randint(0, 2, (D,), generator=torch.Generator().manual_seed(zlib.crc32(repr(k).encode()))) for k in keys]).view(1, -1, 1, D).float().to(X.device) * 2 - 1
    elif key is None: d = (torch.randint(0, 2, (1, n // 128, 1, D), generator=GEN[0], device=X.device) * 2 - 1).float()
    else:      # step 19: one pattern for every block of this key (question, layer, role)
        if key not in ONE: ONE[key] = (torch.randint(0, 2, (1, 1, 1, D), generator=torch.Generator().manual_seed(zlib.crc32(repr(key).encode()))) * 2 - 1).float().to(X.device)
        d = ONE[key]
    r = lambda x: (((x.float().reshape(h, -1, 128, D) @ H[D]) * d) @ H[D]).reshape(h, n, D)
    return r(codec(r(X), role, bits)).to(X.dtype)


if __name__ == '__main__':      # against the released functions: kvarn.py <dir with their sinkhorn.py>
    import sys, importlib.util; sp = importlib.util.spec_from_file_location('sk', sys.argv[1] + '/sinkhorn.py'); K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K); torch.manual_seed(0)
    x = torch.randn(3, 256, 256) * torch.randn(3, 256, 1).mul(.6).exp() * torch.randn(3, 1, 256).mul(.5).exp() * 3 + .4
    for role in 'KV':
        t = x.reshape(-1, 128, 256); t = t.transpose(1, 2) if role == 'K' else t; a = K.variance_normalize_batched(t); b = varn(t); print(role, 'balance equal to theirs:', [float((u - v).abs().max()) for u, v in zip(a, b)])
        q, s, z = [], [], []; bal, c, r = a; lo, hi = bal.amin(2, keepdim=True), bal.amax(2, keepdim=True); s = ((hi - lo) / 3).clamp_min(1e-10); y = (torch.clamp(torch.round((bal - lo) / s), 0, 3) * (r * s) + r * lo) * c; w = codec(x, role); w = w.reshape(-1, 128, 256); w = w.transpose(1, 2) if role == 'K' else w; print('  decode against theirs in fp32, relative', float((w - y).norm() / y.norm()))
        g = t.unflatten(2, (-1, 128)); lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True); s = (hi - lo) / 3; p = (((g - lo) / s).round() * s + lo).flatten(2); e = lambda u: float((u - t).norm() / t.norm()); nt = lambda u: float(((u.norm(dim=(1 if role == 'K' else 2)) / t.norm(dim=(1 if role == 'K' else 2))) - 1).abs().max()); print('  error: KVarN', round(e(w), 4), 'plain 2 bit', round(e(p), 4), '| worst token norm error', round(nt(w), 3), round(nt(p), 3))
