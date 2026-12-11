"""E-0098 exec_4: exact tail-biting Viterbi for the A6 SealKV row, plain PyTorch (any device, incl. sm_120, where the repo's CUDA encoders have no kernel image).
Same problem, column order (d = T-1 .. 0), fp32 accumulation and tie rules (lowest predecessor, lowest cut state) as sealkv.trellis_ref.quantize, so the symbols are identical; trellis_ref runs one DP per cut state
(2^(10-K) of them), this runs only the cuts that can win:
  g[s] = best cost of a path with free start ENDING in s (forward pass), h[s] = best cost of a path with free end STARTING in s (backward pass); both are lower bounds of the closed cost of cut s, so max(g, h) is too.
  The cut argmin(g + h) is solved first (upper bound U); then every other cut with max(g, h) <= U. h is summed in reverse order, so it is shrunk by SLACK (above the fp32 summation error) before it is used as a bound.
State: s = L-K = RB bits; transition new[s] = min over h in [0, 2^K) of a[(h << (RB-K)) | (s >> K)] + (w - cb[(h << RB) | s])^2."""
import torch
L_ = 10; SLACK = 3e-5; STATS = dict(rows=0, cuts=0, redo=0)

def _consts(cb, K):
    RB = L_ - K; S, P = 1 << RB, 1 << K; M = S // P
    return RB, S, P, M, cb.view(P, M, P)                                    # [h, s >> K, s & (P-1)]

def _forward(W, cbv, S, P, M, a, back=None):
    """a [N, S] -> costs after all columns; back [T, N, S] uint8 receives the chosen h."""
    N, T = W.shape; idx = torch.arange(P, dtype=torch.uint8, device=W.device).view(1, P, 1, 1); top = torch.tensor(P, dtype=torch.uint8, device=W.device)
    for i, d in enumerate(range(T - 1, -1, -1)):
        c = torch.sub(W[:, d, None, None, None], cbv[None]); c.mul_(c).add_(a.view(N, P, M, 1))
        if back is None: a = c.amin(1).reshape(N, S)
        else:
            # lowest h on exact ties, as trellis_ref (torch.min / argmin do not promise it on CUDA)
            m = c.amin(1, keepdim=True); back[i] = torch.where(c == m, idx, top).amin(1).reshape(N, S); a = m.reshape(N, S)
    return a

def _backward(W, cb, S, P, a):
    """h[ctx] = min over p of (w_d - cb[ctx << K | p])^2 + h_next[(ctx << K | p) & (S-1)], columns in reverse order."""
    N, T = W.shape; cbm = cb.view(S, P); nxt = torch.arange(S * P, device=W.device) & (S - 1)
    for d in range(T):
        c = torch.sub(W[:, d, None, None], cbm[None]); c.mul_(c).add_(a.index_select(1, nxt).view(N, S, P)); a = c.amin(2)
    return a

def _pinned(S, s0, dev):
    a = torch.full((len(s0), S), float('inf'), device=dev); a[torch.arange(len(s0), device=dev), s0] = 0.0
    return a

def _trace(back, s0, K, RB):
    """symbols of the closed path of cut s0 (start = end = s0). back index i <-> column d = T-1-i."""
    T, N, _ = back.shape; dev = back.device; r = s0.clone(); n = torch.arange(N, device=dev); sym = torch.empty(N, T, dtype=torch.uint8, device=dev)
    for i in range(T - 1, -1, -1):
        h = back[i, n, r].long(); sym[:, T - 1 - i] = (r & ((1 << K) - 1)).to(torch.uint8); r = (h << (RB - K)) | (r >> K)
    return sym

def _chunk(W, cb, K):
    N, T = W.shape; dev = W.device; RB, S, P, M, cbv = _consts(cb, K); n = torch.arange(N, device=dev)
    zero = torch.zeros(N, S, device=dev)
    g = _forward(W, cbv, S, P, M, zero); h = _backward(W, cb, S, P, zero)
    first = (g + h).argmin(1)
    back = torch.empty(T, N, S, dtype=torch.uint8, device=dev)
    best = _forward(W, cbv, S, P, M, _pinned(S, first, dev), back)[n, first]; win = first.clone()
    lb = torch.maximum(g, h * (1 - SLACK)); cand = lb <= best[:, None]; cand[n, first] = False
    rows, cuts = cand.nonzero(as_tuple=True)
    STATS['rows'] += N; STATS['cuts'] += N + len(rows)
    if len(rows):
        cost = torch.empty(len(rows), device=dev)
        for c0 in range(0, len(rows), N):
            r, s = rows[c0:c0 + N], cuts[c0:c0 + N]
            cost[c0:c0 + N] = _forward(W[r], cbv, S, P, M, _pinned(S, s, dev))[torch.arange(len(r), device=dev), s]
        low = best.scatter_reduce(0, rows, cost, 'amin', include_self=True)
        # lowest cut state among all evaluated cuts that reach the minimum
        w = torch.where(best == low, first, torch.full_like(first, S)); hit = cost == low[rows]
        win = w.scatter_reduce(0, rows[hit], cuts[hit], 'amin', include_self=True)
    sym = _trace(back, first, K, RB)
    redo = (win != first).nonzero(as_tuple=True)[0]
    if len(redo):
        STATS['redo'] += len(redo); b2 = back[:, :len(redo)]
        _forward(W[redo], cbv, S, P, M, _pinned(S, win[redo], dev), b2); sym[redo] = _trace(b2, win[redo], K, RB)
    return sym

@torch.no_grad()
def quantize(W, codebook, K, T, chunk=16384):
    """W [..., T] -> uint8 symbols [..., T]; drop-in for sealkv_hf.quantizer._quantize (same fp16 rounding of W and codebook)."""
    assert W.shape[-1] == T and 2 <= K <= 5
    shape = W.shape; W = W.reshape(-1, T).to(torch.float16).float(); cb = codebook.to(torch.float16).float().to(W.device)
    return torch.cat([_chunk(W[i:i + chunk], cb, K) for i in range(0, len(W), chunk)]).reshape(shape)
