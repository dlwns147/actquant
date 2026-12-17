"""E-0128 p78: error lifetime L_h from recorded per-token (a_t, b_t, k_t).
Error E (dk x dv) injected after the write of token t evolves E_{s+1} = a_s (I - b_s k_s k_s^T) E_s (left map on dk; dv columns independent -> one random unit probe per start).
L[start, h] = sum_{d>=0, start+d<T, d<trunc} ||E_{start+d}||^2 / ||E_start||^2.  Batched over starts and heads.
a: [T,H] (gate exp(g), in (0,1)), b: [T,H] (write strength), k: [T,H,D] (L2-normalised, per v-head)."""
import torch

def lifetimes(a, b, k, starts, trunc=16384, seed=0, nprobe=1):
    T, H, D = k.shape; dev = k.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    st = torch.as_tensor(sorted(starts), device=dev)
    S = len(st); L = torch.zeros(S, H, device=dev, dtype=torch.float64)
    E = torch.zeros(S, nprobe, H, D, device=dev)
    for t in range(T):
        # inject probes starting at t (error appears after token t's write, so d=0 term counts 1)
        m = (st == t)
        if m.any():
            e = torch.randn(int(m.sum()), nprobe, H, D, device=dev, generator=gen)
            E[m] = e / e.norm(dim=-1, keepdim=True)
        act = (st <= t) & (t - st < trunc)
        if not act.any(): 
            if (st > t).any(): continue
            break
        Ea = E[act]
        L[act] += (Ea ** 2).sum(-1).mean(1).double()
        # transition into t+1 uses token t+1's (a,b,k)
        if t + 1 < T:
            kt = k[t + 1]; kE = (Ea * kt).sum(-1, keepdim=True)
            Ea = a[t + 1][None, None, :, None] * (Ea - b[t + 1][None, None, :, None] * kt * kE)
            E[act] = Ea
    return L

if __name__ == '__main__':
    torch.manual_seed(0); T, H, D = 600, 4, 16
    a = torch.rand(T, H) * 0.3 + 0.65; k = torch.nn.functional.normalize(torch.randn(T, H, D), dim=-1)
    # test 1: b=0 -> L = sum_{d} prod a^2 ; constant a
    ac = torch.full((T, H), 0.9); L = lifetimes(ac, torch.zeros(T, H), k, [0, 100], trunc=10**6)
    ref0 = (1 - 0.81 ** T) / (1 - 0.81); assert abs(L[0, 0].item() - ref0) < 1e-3 * ref0, (L[0], ref0)
    # test 2: b=1, constant k -> first step kills the k component; random e: after step, component along k removed.
    kc = k[:1].expand(T, H, D).contiguous(); L2 = lifetimes(ac, torch.ones(T, H), kc, [0], trunc=10**6)
    # E_{d} = a^d (I-kk^T)^d e, (I-kk^T) projector -> ||E_d||^2 = a^{2d} ||P e||^2 for d>=1 ; mean ||Pe||^2=(D-1)/D
    ref = 1 + (D - 1) / D * (0.81 / (1 - 0.81)); print(L2[0, 0].item(), ref)
    assert abs(L2[0, 0].item() - ref) < 0.15 * ref   # one probe: sampling noise
    L3 = lifetimes(ac, torch.ones(T, H), kc, [0], trunc=10**6, nprobe=64); assert abs(L3[0, 0].item() - ref) < 0.02 * ref, (L3, ref)
    # trunc
    L4 = lifetimes(ac, torch.zeros(T, H), k, [0], trunc=5); assert abs(L4[0, 0].item() - sum(0.81 ** d for d in range(5))) < 1e-4
    print('life78 selftest OK')
