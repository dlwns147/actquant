"""mix191.py (E-0191 step 1): the h / r mixture law and the two-process exchange. No engine import (CPU-testable: test_mix191.py).
P = final distribution of engine98t.ET.Sampler('prod'): temperature 1, top-k 20, softmax over the 20, HF top-p 0.95 (computed on those 20), renormalised, min-p 0; ids in vocabulary order.
  h = P(</think>)     r = P(. | not </think>)      both after the warp, so h_X with r_X is exactly the sampler's law of plan X
Edges:  </think> outside the top-k / top-p set      -> h = 0 exactly (never closes from this source), r = P
        </think> alone in the kept set (p >= ~.95)  -> h = 1; P has no rest, so r = the same warp of the logits with </think> set to -inf ('fallback'). Never used when both sources are one plan
                                                       (h = 1 always closes); used when the h source declines to close. Counted (flag bit 1).
        after </think> was emitted once             -> plain P of r_src, </think> included as any other token.
Uniforms: row generator seeded with the row seed, token n uses columns n of torch.rand(cap, 2): u_h, u_r. Two uniforms per token, so runs are not token-identical to ET.Sampler (one u); the law is the same."""
import hashlib, datetime
import numpy as np, torch
import torch.distributed as dist

F_H, F_FALL, F_POST = 1, 2, 4          # flags: token came from the h draw | r fallback used | token after the first </think>


def warp(lg, K=20, TP=0.95):
    """[n, V] logits -> ids [n, K] in vocabulary order, probabilities float64 [n, K] summing to 1 (0 = filtered). Same float operations as ET.Sampler up to the final normalisation"""
    tv, ti = torch.topk(lg.float(), K, -1); p = torch.softmax(tv, -1)
    asc = p.flip(-1); rem = asc.cumsum(-1) <= (1 - TP); rem[:, -1] = False; keep = (~rem).flip(-1)
    pr = torch.softmax(torch.where(keep, tv, float('-inf')), -1); order = torch.argsort(ti, -1); pv = pr.gather(1, order).double()
    return ti.gather(1, order), pv / pv.sum(-1, keepdim=True)


def split(lg, TE, K=20, TP=0.95):
    """-> ids, pv (= P), h [n], rids, rv (= r), empty [n] (r had to use the fallback)"""
    ids, pv = warp(lg, K, TP); is_te = ids == TE; hit = is_te.any(-1); rest = pv.masked_fill(is_te, 0.); s = rest.sum(-1); empty = s <= 0
    h = torch.where(empty, 1., torch.where(hit, (pv * is_te).sum(-1), 0.)); m = lg.float().clone(); m[:, TE] = float('-inf'); i2, p2 = warp(m, K, TP)
    return ids, pv, h, torch.where(empty[:, None], i2, ids), torch.where(empty[:, None], p2, rest / s.clamp_min(1e-300)[:, None]), empty


def draw(ids, pv, u):
    """inverse CDF over the kept ids in vocabulary order (= ET.Sampler)"""
    cs = pv.cumsum(-1); c = cs[:, -1]; v = torch.minimum(u.to(cs) * c, torch.nextafter(c, torch.zeros_like(c)))
    j = torch.searchsorted(cs, v[:, None], right=True).clamp_max(pv.shape[1] - 1); return ids.gather(1, j)[:, 0]


class Pair:
    """two processes, gloo over loopback. A dead peer closes its sockets, a hung one hits the timeout: both raise here."""
    def __init__(s, rank, init, timeout=900):
        s.rank = rank; dist.init_process_group('gloo', init_method=init, rank=rank, world_size=2, timeout=datetime.timedelta(seconds=timeout))

    def gather(s, t):
        o = [torch.empty_like(t) for _ in range(2)]; dist.all_gather(o, t); return torch.stack(o)

    def same(s, what, x):
        o = [None, None]; dist.all_gather_object(o, x); assert o[0] == o[1], ('E-0191: the two processes differ in', what, o)

    def close(s): dist.barrier(); dist.destroy_process_group()


class Mixer:
    """rows: dicts with seed, n_end, h_src, r_src ('A' = rank 0 | 'B' = rank 1). step(lg, live) -> next tokens (list over all rows, -1 = not live), identical in both processes."""
    def __init__(s, rows, pair, TE, stops, dev='cpu', K=20, TP=0.95, every=256):
        n = len(rows); s.rows, s.pair, s.TE, s.stops, s.dev, s.K, s.TP, s.every = rows, pair, TE, set(stops), dev, K, TP, every; s.cap = max(x['n_end'] for x in rows)
        s.U = torch.stack([torch.rand(s.cap, 2, generator=torch.Generator().manual_seed(int(x['seed'])), dtype=torch.float64) for x in rows])
        s.hs, s.rs = (torch.tensor(['AB'.index(x[k]) for x in rows]) for k in ('h_src', 'r_src')); s.ix = torch.arange(n)
        s.closed = torch.zeros(n, dtype=torch.bool); s.n = torch.zeros(n, dtype=torch.long); s.gen = [[] for _ in rows]; s.ended = [False] * n; s.steps = 0; s.hash = hashlib.blake2b(digest_size=8); s.checks = 0
        s.rec = np.zeros((n, s.cap, 4), np.float32); s.fl = np.zeros((n, s.cap), np.uint8)      # rec: raw log p(</think>), h, raw log p(chosen), raw entropy

    @torch.no_grad()
    def step(s, lg, live):
        """lg [n, V] of this process; rows not in live are ignored"""
        L = lg.float().reshape(len(s.rows), -1); lv = torch.zeros(len(s.rows), dtype=torch.bool); lv[live] = True; assert [r for r in range(len(s.rows)) if not s.ended[r]] == list(live), 'live set differs from the mixer'
        u = s.U[s.ix, s.n.clamp_max(s.cap - 1)]; ur = u[:, 1].to(L.device); lsm = torch.log_softmax(L, -1); ent = -(lsm.exp() * lsm).sum(-1)
        ids, pv, h, ri, rv, empty = split(L, s.TE, s.K, s.TP)
        mine = torch.stack([h, draw(ri, rv, ur).double(), draw(ids, pv, ur).double(), empty.double(), torch.isfinite(ent).double()], 1).cpu()
        o = s.pair.gather(mine); assert bool(o[:, lv, 4].all()), ('non-finite logits', torch.nonzero(o[:, :, 4] == 0).tolist())
        H, R = o[s.hs, s.ix], o[s.rs, s.ix]
        stop = ~s.closed & (u[:, 0] < H[:, 0]); tk = torch.where(s.closed, R[:, 2], torch.where(stop, float(s.TE), R[:, 1])).long(); fall = ~s.closed & ~stop & (R[:, 3] > 0)
        S = torch.stack([lsm[:, s.TE], h.float(), lsm.gather(1, tk.to(L.device)[:, None])[:, 0], ent], 1).cpu().numpy(); f = (stop * F_H + fall * F_FALL + s.closed * F_POST).numpy().astype(np.uint8)
        i = np.array(live); k = s.n[lv].numpy(); s.rec[i, k] = S[i]; s.fl[i, k] = f[i]; tk = torch.where(lv, tk, -1); s.closed |= lv & (tk == s.TE); s.n += lv; out = tk.tolist()
        for r in live:
            s.gen[r].append(out[r]); s.ended[r] = out[r] in s.stops or len(s.gen[r]) >= s.rows[r]['n_end']
        s.steps += 1; s.hash.update(tk.numpy().tobytes() + np.array(s.ended).tobytes())
        if s.steps % s.every == 0: s.check()
        return out

    def check(s):
        """token histories, live sets and step counts of both processes are identical (running hash)"""
        o = s.pair.gather(torch.tensor([s.steps, int.from_bytes(s.hash.digest(), 'little', signed=True)])); assert torch.equal(o[0], o[1]), ('E-0191: histories differ', o.tolist()); s.checks += 1

    def arrays(s):
        """flat over rows, row r = off[r]:off[r + 1], one entry per generated token (token 0 included)"""
        n = [len(g) for g in s.gen]; c = lambda a: np.concatenate([a[r, :k] for r, k in enumerate(n)]); q = c(s.rec)
        return dict(off=np.cumsum([0] + n), lp_te=q[:, 0], h=q[:, 1], lp=q[:, 2].astype(np.float16), ent=q[:, 3].astype(np.float16), flags=c(s.fl))
