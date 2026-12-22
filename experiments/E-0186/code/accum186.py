"""E-0186 addendum C (run186 --accum, default off): ACCUMULATED read error of the codec residuals on the frozen R0 trajectory, GDN only.
Per GDN layer and head, online in the arms pass, everything zero at t_b. A_t, q_t, E_t = the R0 ROW's own transition, query and codec
residual (E_t = Q(S'_t) - S'_t); P_m = the arm's matched removal (h186.matched_removal, FRAC) applied to E_t with the live bases s.B and column
order s.perm and ONE target per head and write T = min(rho ||E||^2, attainable X, R, Xw) = the live rule evaluated on the R0 residual (V may
fall short of T, as live; removed energy is recorded).
  U <- A U + E            C_m <- A C_m + P_m(E)          m in X, V, R      (U = codec state - exact shadow driven by R0's inputs)
Read of step s (n0 + 1 .. n0 + W), BEFORE the write of step s: acc_0 = ||q^T A_s U||^2, acc_m = ||q^T A_s (U - C_m)||^2, accC_m = ||q^T A_s C_m||^2.
Independent-write counterpart over the SAME (read, write) pairs, sum_t ||z_st||^2, z_st = q_s^T A_s .. A_{t+1} (E_t - P_m(E_t)):
  ind_*  exact: second moment M_m <- A M_m A^T + (E - P_m)(E - P_m)^T, read q^T M_m q (no sampling error; primary)
  sgn_*  control: the recursions of U, C_m with one random sign per (write, layer, head, replica), the SAME sign for E and P_m, mean of NREP
Live rows (all arms, own trajectory): G_i <- A_i G_i + E_i - dE_i = the row's EFFECTIVE state - an exact shadow driven by that row's inputs
(exact by linearity of the GDN write in S), read with the row's own q: live_i = ||q_i^T A_i G_i||^2. live_R0 == acc_0; F, EX == 0.
The module draws only from its own generator and writes nothing the model or the live arms read."""
import torch
import h186 as HK

ARMS = ('X', 'V', 'R')
SEGS = ((1, 64), (65, 128), (129, 1 << 30))          # read index s - n0
KEYS = ['n'] + ['acc_0'] + [f'acc_{m}' for m in ARMS] + [f'accC_{m}' for m in ARMS] + ['ind_0'] + [f'ind_{m}' for m in ARMS] + ['sgn_0'] + [f'sgn_{m}' for m in ARMS]
WKEYS = ['e2', 'target'] + [f'rem_{m}' for m in ARMS]
NREP = 8


def app_A(Z, k, la, be):
    """A Z = a (Z - beta k (k^T Z)); Z [n, H, K, V]; k [H, K], la / be [H] (one trajectory) or with a leading n (one per row)"""
    if k.dim() == 2: k, la, be = k[None], la[None], be[None]
    return HK.gdn_apply_A(Z, k.expand(Z.shape[0], -1, -1), la, be)


def read2(Z, q):
    """||q^T Z||^2 per head: Z [n, H, K, V], q [H, K] or [n, H, K] -> [n, H]"""
    if q.dim() == 2: q = q[None].expand(Z.shape[0], -1, -1)
    return torch.einsum('nhk,nhkv->nhv', q, Z).pow(2).sum(-1)


class Accum:
    def __init__(s, NL, H, Kr, Vd, rows, dev, n0, seed=0, nrep=NREP):
        s.NL, s.H, s.Kr, s.Vd, s.rows, s.dev, s.n0, s.nrep = NL, H, Kr, Vd, list(rows), dev, n0, nrep
        s.i0 = s.rows.index('R0'); s.st = {}
        s.gen = torch.Generator(device=dev); s.gen.manual_seed(int(seed) * 100003 + 77)
        z = lambda *a: torch.zeros(*a, dtype=torch.float64, device=dev)
        s.out = z(NL, len(SEGS), len(KEYS), H); s.live = z(NL, len(SEGS), len(s.rows), H); s.wr = z(NL, len(WKEYS), H)
        s.rep = z(NL, len(SEGS), nrep, 1 + len(ARMS))      # head sums per replica (sampling error of the sign control)

    def signs(s): return (torch.randint(0, 2, (s.nrep, s.H), generator=s.gen, device=s.dev) * 2 - 1).float()

    def read(s, j, n, q, k, la, be):
        """step n: transport every accumulator by A_n and read it; q, k [b, H, K], la, be [b, H] of the arms batch"""
        st = s.st.get(j)
        if st is None: return
        i = s.i0; q0, A0 = q[i], (k[i], la[i], be[i]); na = 1 + len(ARMS)
        g = next(x for x, (lo, hi) in enumerate(SEGS) if lo <= n - s.n0 <= hi)
        UC = st['UC'] = app_A(st['UC'], *A0)                                         # [4, H, K, V]: U, C_X, C_V, C_R
        acc = read2(torch.cat([UC[:1], UC[:1] - UC[1:]]), q0); cc = read2(UC[1:], q0)
        M = app_A(st['M'], *A0).transpose(-1, -2); M = st['M'] = app_A(M, *A0)          # A M A^T (M symmetric)
        ind = torch.einsum('hk,nhkl,hl->nh', q0, M, q0)
        Z = st['Z'] = app_A(st['Z'].flatten(0, 1), *A0).view(s.nrep, na, s.H, s.Kr, s.Vd)          # signed U, C_m
        sg = read2(torch.cat([Z[:, :1], Z[:, :1] - Z[:, 1:]], 1).flatten(0, 1), q0).view(s.nrep, na, s.H)
        s.out[j, g] += torch.cat([torch.ones_like(acc[:1]), acc, cc, ind, sg.mean(0)]).double()
        s.rep[j, g] += sg.double().sum(-1)
        G = st['G'] = app_A(st['G'], k, la, be); s.live[j, g] += read2(G, q).double()

    def write(s, j, E, dE, B, rho, perm, sign=None):
        """window write: E, dE [b, H, K, V] live residuals and live removals of every row; B the live bases of layer j"""
        assert HK.FRAC, '--accum needs --frac_match'
        st = s.st.get(j); H, K, V = s.H, s.Kr, s.Vd; na = 1 + len(ARMS)
        if st is None:
            z = lambda *a: torch.zeros(*a, H, K, V, device=s.dev)
            st = s.st[j] = dict(UC=z(na), M=torch.zeros(na, H, K, K, device=s.dev), Z=z(s.nrep, na), G=z(len(s.rows)))
        E0 = E[s.i0]; e2 = (E0 * E0).sum((-2, -1)); T = rho * e2
        for m in HK.ARMS_MATCHED: T = torch.minimum(T, HK.proj_energy(E0, B[m]))
        P = torch.stack([HK.matched_removal(E0[None], B[m][None], T[None], perm)[0][0] for m in ARMS])
        EP = torch.cat([E0[None], P]); Rm = torch.cat([E0[None], E0[None] - P])
        st['UC'] = st['UC'] + EP
        st['M'] = st['M'] + Rm @ Rm.transpose(-1, -2)
        sg = s.signs() if sign is None else sign
        st['Z'] = st['Z'] + sg[:, None, :, None, None] * EP[None]
        st['G'] = st['G'] + (E - dE)
        s.wr[j] += torch.cat([e2[None], T[None], (P * P).sum((-2, -1))]).double()

    def result(s):
        l = lambda t: [[[float(f'{v:.7g}') for v in r] for r in x] for x in t.cpu().tolist()]
        return dict(keys=KEYS, wkeys=WKEYS, arms=list(ARMS), segs=['1-64', '65-128', '129-256'], rows=s.rows, nrep=s.nrep,
                    out=[l(x) for x in s.out], live=[l(x) for x in s.live], write=l(s.wr), rep=[l(x) for x in s.rep],
                    layout='out [layer][seg][key][head], live [layer][seg][row][head], write [layer][wkey][head], rep [layer][seg][replica][0,X,V,R]')
